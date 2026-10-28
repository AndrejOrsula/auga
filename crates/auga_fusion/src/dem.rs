//! The DEM derived view — per-column zero-crossing extraction over the
//! dirty set.
//!
//! Candidate discovery currently traverses all allocated
//! blocks; voxel-column scans are limited to dirty footprints. It produces
//! [`DemCell`] values whose honesty is
//! carried by the type system (an `Unobserved` cell has no height, σ or
//! source field at all).
//!
//! # The zero-crossing rule, exactly
//!
//! One DEM cell per voxel column (global voxel (x, y) — [`DemColumn`]).
//! Each column's voxel stack is scanned **top-down** (descending global
//! z), in the canonical block/voxel order (sorted [`BlockId`], x-fastest
//! in-block layout — the column picks its (x, y) lane out of each block).
//!
//! A **crossing** is a pair of voxels that are
//!
//! 1. **vertically adjacent on the global lattice** (`gz_upper ==
//!    gz_lower + 1` — a pair bridging an unobserved or unallocated gap is
//!    *never* interpolated across; that column reports honestly instead),
//! 2. **both observed** (`weight > 0` on both), and
//! 3. sign-changing in stored fixed-point sdf: **`sdf_upper > 0` and
//!    `sdf_lower <= 0`**. A voxel storing exactly
//!    `sdf == 0` is therefore reported as the surface via the pair
//!    *above* it (`t = 1`, height at its centre).
//!
//! When several crossings exist in one column (an overhang), the
//! **topmost** wins — the scan stops at the first crossing from above. A
//! DEM is what a sensor looking down would see: the overhang, not the
//! terrain beneath it.
//!
//! The surface height interpolates **between the two voxel centres** with
//! the decoded `f32` sdf values ([`sdf_from_fixed`]):
//!
//! ```text
//! t = s_u / (s_u − s_l)               // ∈ (0, 1]; s_u > 0, s_l ≤ 0
//! h = z_u − t·voxel_size              // z_u = (gz_u + 0.5)·voxel_size
//! ```
//!
//! # No gap filling, ever
//!
//! Nothing is borrowed from neighbouring columns and nothing is bridged
//! across unobserved voxels. A column with no valid crossing is
//! [`Unobserved`](auga_core::DemCell::Unobserved) with a stated reason
//! (`NeverObserved` when no voxel in the column was ever observed,
//! `NoCrossing` otherwise) — never a plausible height. Inpainting, if it
//! ever exists, is a separate labelled view.
//!
//! # A crossing still has to survive the report's precision
//!
//! The scan solves the height in `f64`;
//! [`SurfaceEstimate::height`](auga_core::SurfaceEstimate::height) is
//! `f32`. On a large enough voxel lattice a perfectly good `f64` height
//! narrows to `±inf` — `(gz + ½)·voxel_size` passes `f32::MAX` well
//! inside the `voxel_size` range
//! [`MapParams`](auga_core::map::MapParams) admits ("finite and
//! positive"). `±∞ m` is not a measurement, so that column is
//! [`Unobserved`](auga_core::DemCell::Unobserved) with reason
//! [`HeightNotRepresentable`](auga_core::UnobservedReason::HeightNotRepresentable)
//! — *not* `NoCrossing`, because the evidence is not what is missing.
//!
//! The two report-precision checks are deliberately symmetric: σ through
//! [`PositiveFinite::new`](auga_core::PositiveFinite::new), the height
//! through `f32::is_finite`. Both degrade the whole cell rather than
//! reporting half an estimate, both name the quantity the report cannot
//! carry —
//! [`SigmaNotRepresentable`](auga_core::UnobservedReason::SigmaNotRepresentable)
//! and `HeightNotRepresentable`, never `NoCrossing` — and neither panics.
//! Together they are what makes the height in a `DemView`-produced
//! [`SurfaceEstimate`] finite by construction — the type does not enforce
//! it, [`DemView`]'s classification step does.
//!
//! The honesty above is not only a property of this extraction. The three
//! cell shapes are enforced by [`DemCell`]'s own
//! definition, and the snippets below are the check a reader can run. On
//! the channel this workspace builds on (`rust-toolchain.toml` says
//! `channel = "1.98.1"`), `rustdoc` verifies only that a `compile_fail`
//! snippet *fails*, never that it failed for the annotated reason; the code
//! check exists but is nightly-gated, so it runs only under nightly or
//! `RUSTC_BOOTSTRAP=1` — and even there it asks only whether the annotated
//! code is *among* the errors emitted. So the
//! compiling snippet comes first and pins the other two under either
//! behaviour: it is the same program **minus** the line that reads data out
//! of an arm which has none, and it names every type the failing snippets
//! use.
//!
//! ```
//! use auga_core::{DemCell, NonEmptySourceMask, PositiveFinite, SurfaceEstimate,
//!                 UnobservedReason};
//!
//! let cell = DemCell::Unobserved { reason: UnobservedReason::NeverObserved };
//! // Reading an estimate requires matching the measured arms; the
//! // unobserved arm binds a reason and nothing else.
//! match cell {
//!     DemCell::Observed { estimate, age } | DemCell::Stale { estimate, age } => {
//!         let _ = (estimate.height, estimate.sigma.get(), estimate.sources.bits(), age);
//!     }
//!     DemCell::Unobserved { reason } => assert_eq!(reason, UnobservedReason::NeverObserved),
//! }
//! assert!(cell.estimate().is_none() && cell.age().is_none());
//! // σ and provenance carry their honesty in their own types, and both
//! // refuse the dishonest value rather than encoding it.
//! assert!(PositiveFinite::<f32>::new(0.0).is_err(), "σ = 0 is not representable");
//! assert!(PositiveFinite::<f32>::new(f32::NAN).is_err(), "σ = NaN is not representable");
//! assert!(NonEmptySourceMask::new(0).is_none(), "empty provenance is not representable");
//! let _ = SurfaceEstimate {
//!     height: 1.0,
//!     sigma: PositiveFinite::new(0.01).unwrap(),
//!     sources: NonEmptySourceMask::new(0b1).unwrap(),
//! };
//! ```
//!
//! An `Unobserved` cell has no height to read — the field does not exist:
//!
//! ```compile_fail,E0026
//! use auga_core::DemCell;
//!
//! fn height(cell: DemCell) -> f32 {
//!     match cell {
//!         DemCell::Unobserved { estimate, .. } => estimate.height,
//!         _ => 0.0,
//!     }
//! }
//! ```
//!
//! …and a measured estimate cannot be built with a bare, unvalidated σ:
//!
//! ```compile_fail,E0308
//! use auga_core::{NonEmptySourceMask, SurfaceEstimate};
//!
//! fn estimate() -> SurfaceEstimate {
//!     SurfaceEstimate {
//!         height: 1.0,
//!         sigma: 0.0,
//!         sources: NonEmptySourceMask::new(0b1).unwrap(),
//!     }
//! }
//! ```
//!
//! # The five-term σ composition
//!
//! ```text
//! σ_cell² = σ_voxel² + σ_interp² + σ_pose² + σ_calib² + σ_age²
//! ```
//!
//! Composition is **root-sum-square**: each term is modelled as an
//! independent zero-mean error on the reported height, so their variances
//! add; no term is silently dropped. Term by term:
//!
//! - **σ_voxel** — the fused evidence's own disagreement, from `m2` +
//!   weight. Per bracketing voxel the variance of the
//!   *stored mean* sdf is `(m2/M2_FIXED_ONE)/W² · trunc²` m² (Welford
//!   `m2/W` is the sample variance, one more `/W` for the mean; `W` in
//!   integer weight units is treated as the effective sample count —
//!   exact for `w_provider = 1`, an approximation otherwise, documented
//!   not hidden). Both voxels' variances propagate through the lerp
//!   Jacobian below. The `voxel_size/√12` alternative is **rejected**
//!   here: it models the surface as uniformly placed within one voxel,
//!   which is exactly what sub-voxel interpolation removes; the honest
//!   discretisation residual is σ_interp.
//! - **σ_interp** — the fixed-point quantisation of the two sdf
//!   endpoints propagated through the lerp. Each stored sdf carries a
//!   uniform quantisation error of variance `lsb²/12`,
//!   `lsb = trunc/32767` metres ([`SDF_FIXED_ONE`]). With
//!   `∂h/∂s_u = −v·(−s_l)/(s_u−s_l)²` and `∂h/∂s_l = −v·s_u/(s_u−s_l)²`:
//!   `σ_interp² = (J_u² + J_l²)·lsb²/12`. Worst case (since
//!   `s_u² + s_l² ≤ (s_u−s_l)²` for `s_u > 0 ≥ s_l`, and
//!   `s_u − s_l ≥ lsb`): `σ_interp ≤ voxel_size/√12` — the classic bound
//!   re-emerges as the *ceiling* of this term, not its value. It is also
//!   strictly positive, which is what guarantees the composed σ satisfies
//!   [`PositiveFinite`].
//! - **σ_pose**, **σ_calib** — **plumbed inputs** ([`DemSigmaInputs`]),
//!   never omitted: the 1-σ *vertical* (z-translation) components of the
//!   pose-resolution and calibration-residual uncertainties, takeable
//!   directly from a [`FrameTransformUncertainty`]'s covariance diagonals
//!   ([`DemSigmaInputs::from_frame_uncertainty`]). On analytic data both
//!   are exactly zero — a stated zero input, not a dropped term. - **σ_age** — `age_std_m_per_s · age` metres, with
//!   `age = now − last_update` (see below).
//!
//! # Stale classification (a reporting boundary, not decay)
//!
//! `age = now − min(last_update of the two blocks holding the bracketing
//! voxels)` — the *older* block bounds the estimate's freshness
//! (conservative), and `now` is **caller-supplied session time**. A negative span (caller
//! passed a `now` before the data's stamp) saturates to zero. A measured
//! cell with `age > stale_after` is reported
//! [`Stale`](auga_core::DemCell::Stale) — same estimate, σ including the
//! age term, **never** promoted to `Observed`; `age ≤ stale_after` is
//! `Observed`. A
//! consumer chooses its own freshness policy via the threshold instead of
//! inheriting one.
//!
//! Staleness of a **clean** (not-dirtied) column is as of that column's
//! last recomputation inside a returned patch; [`DemView::cell`] and
//! [`DemView::snapshot`] re-*classify* stored columns against the current
//! `now` on demand — classification is a timestamp comparison, never a
//! rescan, so the incremental contract holds.
//!
//! # Incrementality and determinism
//!
//! [`DemView::update`] recomputes exactly the columns over the dirty
//! blocks' (x, y) footprints — a dirty block anywhere in a column's stack
//! invalidates the whole column (the surface may have moved into or out
//! of it), so the unit of invalidation is the footprint, and clean
//! footprints are **never rescanned** ([`DemView::columns_scanned`] is
//! the proof handle the tests use). Iteration is sorted everywhere:
//! footprints ascending, patch cells in ascending [`DemColumn`] order,
//! stored state in a `BTreeMap` — no `HashMap` on any result path, no
//! clock reads, no panics.
//!
//! [`DerivedView`]: auga_core::DerivedView
//! [`DirtySet`]: auga_core::DirtySet
//! [`DemColumn`]: auga_core::DemColumn
//! [`sdf_from_fixed`]: auga_core::map::sdf_from_fixed
//! [`SDF_FIXED_ONE`]: auga_core::map::SDF_FIXED_ONE
//! [`PositiveFinite`]: auga_core::PositiveFinite
//! [`FrameTransformUncertainty`]: auga_core::FrameTransformUncertainty

use std::collections::{BTreeMap, BTreeSet};

use auga_core::map::{
    BlockId, Map, SDF_FIXED_ONE, VOXELS_PER_SIDE, Voxel, VoxelBlock, VoxelIndex, sdf_from_fixed,
};
use auga_core::{
    DemCell, DemColumn, DerivedView, DirtySet, Duration, FrameTransformUncertainty,
    NonEmptySourceMask, PositiveFinite, SurfaceEstimate, Timestamp, UnobservedReason,
};

use crate::cpu::M2_FIXED_ONE;

/// A failure to construct the DEM view or its parameters.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum DemError {
    /// A constructor parameter failed validation.
    #[error("invalid DEM view parameter: {what}")]
    InvalidParams {
        /// What was wrong.
        what: &'static str,
    },
}

/// The plumbed σ inputs of the five-term composition (module docs): the
/// pose, calibration and age terms the extraction itself cannot measure.
///
/// Every field is a validated **finite, non-negative** metres-level 1-σ
/// input. Zero is legal *as a stated value* — analytic truth genuinely
/// has zero pose and calibration error — but there is no `Default`: the
/// caller states every term, term by term.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DemSigmaInputs {
    pose_std_m: f64,
    calib_std_m: f64,
    age_std_m_per_s: f64,
}

impl DemSigmaInputs {
    /// # Errors
    ///
    /// [`DemError::InvalidParams`] when any input is negative or
    /// non-finite.
    pub fn new(pose_std_m: f64, calib_std_m: f64, age_std_m_per_s: f64) -> Result<Self, DemError> {
        for (value, what) in [
            (pose_std_m, "pose_std_m must be finite and >= 0"),
            (calib_std_m, "calib_std_m must be finite and >= 0"),
            (age_std_m_per_s, "age_std_m_per_s must be finite and >= 0"),
        ] {
            if !(value.is_finite() && value >= 0.0) {
                return Err(DemError::InvalidParams { what });
            }
        }
        Ok(Self {
            pose_std_m,
            calib_std_m,
            age_std_m_per_s,
        })
    }

    /// σ inputs taken from a [`FrameTransformUncertainty`]: the pose and
    /// calibration terms are the square roots of the **z-translation**
    /// diagonal entries of the two 6×6 covariances, i.e. the vertical 1-σ each transform
    /// contributes to a height. `age_std_m_per_s` is stated separately
    /// (it is not a transform property).
    ///
    /// # Errors
    ///
    /// [`DemError::InvalidParams`] when `age_std_m_per_s` is negative or
    /// non-finite (the covariance diagonals are non-negative and finite
    /// by [`Covariance6`](auga_core::Covariance6)'s own construction).
    pub fn from_frame_uncertainty(
        uncertainty: &FrameTransformUncertainty,
        age_std_m_per_s: f64,
    ) -> Result<Self, DemError> {
        let pose_std_m = uncertainty.pose_covariance.diagonal()[2].sqrt();
        let calib_std_m = uncertainty.calibration_covariance.diagonal()[2].sqrt();
        Self::new(pose_std_m, calib_std_m, age_std_m_per_s)
    }

    /// The 1-σ vertical pose-resolution input, metres.
    #[must_use]
    pub const fn pose_std_m(&self) -> f64 {
        self.pose_std_m
    }

    /// The 1-σ vertical calibration-residual input, metres.
    #[must_use]
    pub const fn calib_std_m(&self) -> f64 {
        self.calib_std_m
    }

    /// The age term's growth rate, metres of σ per second of age.
    #[must_use]
    pub const fn age_std_m_per_s(&self) -> f64 {
        self.age_std_m_per_s
    }
}

/// Validated construction parameters for [`DemView`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DemViewParams {
    /// Measured cells older than this are classified
    /// [`DemCell::Stale`] — strictly older; `age == stale_after` is still
    /// `Observed`. Must be non-negative.
    pub stale_after: Duration,
    /// The plumbed σ inputs (pose, calibration, age rate).
    pub sigma: DemSigmaInputs,
}

/// The extracted state of one column, classification-free: what the scan
/// found, without the `now`-dependent Observed/Stale split, so that
/// re-*classifying* a clean column never requires re-*scanning* it.
#[derive(Debug, Clone, Copy, PartialEq)]
struct ColumnRecord {
    /// The topmost crossing, if one exists.
    surface: Option<RawSurface>,
    /// Whether any observed voxel exists in the column (distinguishes
    /// `NeverObserved` from `NoCrossing`).
    saw_observed: bool,
}

/// A raw surface solution: height plus the map-derived variance terms and
/// the provenance the classification step turns into a
/// [`SurfaceEstimate`].
#[derive(Debug, Clone, Copy, PartialEq)]
struct RawSurface {
    /// Interpolated surface height, metres (f64 until the final report).
    height: f64,
    /// σ_voxel² — m2/weight of both endpoints through the lerp Jacobian, m².
    var_voxel: f64,
    /// σ_interp² — fixed-point quantisation through the lerp Jacobian, m².
    /// Strictly positive.
    var_interp: f64,
    /// Union of the two bracketing voxels' provider masks (non-empty).
    sources: NonEmptySourceMask,
    /// The **older** `last_update` of the block(s) holding the two
    /// bracketing voxels — the conservative freshness bound.
    last_update: Timestamp,
}

/// The upper (already-visited) voxel carried down the top-down scan.
#[derive(Debug, Clone, Copy)]
struct UpperVoxel {
    gz: i64,
    sdf: i16,
    m2: u16,
    weight: u16,
    sources: u8,
    last_update: Timestamp,
}

/// The DEM produced by one extraction: the recomputed columns and their
/// cells, in ascending [`DemColumn`] order.
///
/// From [`DemView::update`] this covers exactly the dirty footprints'
/// columns (a *patch*); from [`DemView::rebuild`] / [`DemView::snapshot`]
/// it covers every column the view has ever extracted.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DemPatch {
    /// Sorted by column, no duplicates.
    cells: Vec<(DemColumn, DemCell)>,
}

impl DemPatch {
    /// The cells, ascending [`DemColumn`] order.
    #[must_use]
    pub fn cells(&self) -> &[(DemColumn, DemCell)] {
        &self.cells
    }

    /// The cell for `column`, if this patch covers it.
    #[must_use]
    pub fn get(&self, column: DemColumn) -> Option<&DemCell> {
        self.cells
            .binary_search_by_key(&column, |(c, _)| *c)
            .ok()
            .map(|i| &self.cells[i].1)
    }

    /// Number of covered columns.
    #[must_use]
    pub fn len(&self) -> usize {
        self.cells.len()
    }

    /// Whether the patch covers no column.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }
}

/// The DEM derived view — see the [module docs](self) for the crossing
/// rule, the σ composition and the incremental contract.
///
/// ```
/// use auga_core::map::{Map, MapParams, Voxel, sdf_to_fixed};
/// use auga_core::{DemCell, DerivedView, DirtySet, Duration, Timestamp};
/// use auga_fusion::dem::{DemSigmaInputs, DemView, DemViewParams};
///
/// let mut map = Map::new(MapParams {
///     voxel_size: 0.05,
///     truncation_voxels: 4.0,
///     block_capacity: 8,
///     bounds: None,
/// })
/// .unwrap();
/// // One observed column: free above (+), inside material (−) below.
/// let trunc = map.truncation_distance();
/// let stamp = Timestamp::from_nanos(1_000);
/// let id = auga_core::map::BlockId::new(0, 0, 0);
/// let block = map.allocate(id, stamp).unwrap();
/// for (lz, d) in [(3_u8, 0.075_f32), (2, 0.025), (1, -0.025), (0, -0.075)] {
///     let vi = auga_core::map::VoxelIndex::new(4, 4, lz).unwrap();
///     block.set_voxel(vi, Voxel {
///         sdf: sdf_to_fixed(d, trunc).unwrap(),
///         weight: 1,
///         sources: 0b1,
///         ..Voxel::default()
///     });
/// }
/// map.record_observation(id, stamp);
///
/// let mut view = DemView::new(
///     DemViewParams {
///         stale_after: Duration::from_secs(60),
///         sigma: DemSigmaInputs::new(0.0, 0.0, 0.0).unwrap(),
///     },
///     stamp,
/// )
/// .unwrap();
/// let patch = view.update(&map, &DirtySet::from_blocks(vec![id]));
/// let cell = patch.get(auga_core::DemColumn::new(4, 4)).unwrap();
/// let DemCell::Observed { estimate, .. } = cell else {
///     panic!("fresh crossing must be Observed");
/// };
/// // Crossing midway between the voxel centres at z = 0.075 and 0.125:
/// assert!((estimate.height - 0.1).abs() < 1e-4);
/// ```
#[derive(Debug, Clone)]
pub struct DemView {
    params: DemViewParams,
    /// Caller-supplied session time used for age/staleness classification.
    now: Timestamp,
    /// Every column ever extracted, sorted (BTreeMap — deterministic
    /// iteration, never hash order).
    records: BTreeMap<DemColumn, ColumnRecord>,
    /// Voxel size of the map that populated `records`; absent before the
    /// first non-empty update.
    voxel_size: Option<f32>,
    /// Cumulative column *scans* (recomputations) — the incremental
    /// contract's proof handle: classification never increments this.
    columns_scanned: u64,
}

impl DemView {
    /// A view from validated parameters. `now` is the caller's session
    /// time for age/staleness classification (no clock is ever read).
    ///
    /// # Errors
    ///
    /// [`DemError::InvalidParams`] when `stale_after` is negative
    /// (σ inputs validate at [`DemSigmaInputs::new`]).
    pub fn new(params: DemViewParams, now: Timestamp) -> Result<Self, DemError> {
        if params.stale_after < Duration::ZERO {
            return Err(DemError::InvalidParams {
                what: "stale_after must be non-negative",
            });
        }
        Ok(Self {
            params,
            now,
            records: BTreeMap::new(),
            voxel_size: None,
            columns_scanned: 0,
        })
    }

    /// The validated parameters.
    #[must_use]
    pub const fn params(&self) -> &DemViewParams {
        &self.params
    }

    /// The session time the next classification uses.
    #[must_use]
    pub const fn now(&self) -> Timestamp {
        self.now
    }

    /// The voxel size of the map that populated this view, if it has been
    /// populated by an update or rebuild.
    #[must_use]
    pub const fn voxel_size(&self) -> Option<f32> {
        self.voxel_size
    }

    /// Advances the caller-supplied session time. Affects only
    /// *classification* (age, Observed/Stale, the age σ term) — never
    /// triggers a rescan.
    pub const fn set_now(&mut self, now: Timestamp) {
        self.now = now;
    }

    /// Cumulative number of column scans (recomputations) this view has
    /// performed. Classification does not count — this is the handle the
    /// incremental tests use to prove clean columns are not recomputed.
    #[must_use]
    pub const fn columns_scanned(&self) -> u64 {
        self.columns_scanned
    }

    /// Full rebuild (test/bring-up entry): forgets all stored columns and
    /// re-extracts every allocated block's footprint, returning the
    /// complete DEM. Equivalent to [`DemView::update`] with every
    /// allocated block dirty on an empty view.
    pub fn rebuild(&mut self, map: &Map) -> DemPatch {
        self.records.clear();
        self.voxel_size = None;
        let all = DirtySet::from_blocks(map.iter_sorted().map(|(id, _, _)| id).collect());
        self.update(map, &all)
    }

    /// The full stored DEM, re-classified against the current `now`
    /// (classification only — no column is rescanned).
    #[must_use]
    pub fn snapshot(&self) -> DemPatch {
        DemPatch {
            cells: self
                .records
                .iter()
                .map(|(column, record)| (*column, self.classify(record)))
                .collect(),
        }
    }

    /// The stored cell for `column`, re-classified against the current
    /// `now`; `None` when the view has never extracted that column
    /// (out-of-domain — distinct from an in-domain `Unobserved`).
    #[must_use]
    pub fn cell(&self, column: DemColumn) -> Option<DemCell> {
        self.records.get(&column).map(|r| self.classify(r))
    }

    /// Turns a classification-free record into a [`DemCell`] using the
    /// current `now` and the plumbed σ inputs (module docs: the five-term
    /// composition and the Stale rule).
    ///
    /// **The only writer of
    /// [`SurfaceEstimate::height`](auga_core::SurfaceEstimate::height) on
    /// any path a [`DemView`] can reach**, and the reason a consumer may
    /// treat that height as finite: both narrowings to the reported `f32`
    /// are checked here, and either failure degrades the cell to
    /// [`DemCell::Unobserved`] rather than reporting a value nothing
    /// measured (module docs).
    fn classify(&self, record: &ColumnRecord) -> DemCell {
        let Some(raw) = &record.surface else {
            return DemCell::Unobserved {
                reason: if record.saw_observed {
                    UnobservedReason::NoCrossing
                } else {
                    UnobservedReason::NeverObserved
                },
            };
        };
        // Age saturates at zero: a `now` earlier than the evidence stamp
        // is a caller inconsistency, reported as "fresh", never negative.
        // A positive span wider than Duration's signed nanosecond range is
        // older than every `stale_after`; its reported age saturates at the
        // range's end. A negative span still means the caller's `now`
        // predates the evidence stamp.
        let (age, beyond_range) = match self.now.checked_duration_since(raw.last_update) {
            Some(age) => (age.max(Duration::ZERO), false),
            None if self.now > raw.last_update => (Duration::from_nanos(i64::MAX), true),
            None => (Duration::ZERO, false),
        };
        let sigma = &self.params.sigma;
        let sigma_age = sigma.age_std_m_per_s * age.as_secs_f64();
        // RSS of the five terms — see the module docs.
        let var_total = raw.var_voxel
            + raw.var_interp
            + sigma.pose_std_m * sigma.pose_std_m
            + sigma.calib_std_m * sigma.calib_std_m
            + sigma_age * sigma_age;
        #[allow(clippy::cast_possible_truncation)] // reported precision is f32 by contract
        let sigma_f32 = var_total.sqrt() as f32;
        // The fallback refuses to report an estimate whose σ is invalid
        // rather than fabricate one — and never panics. It is
        // reachable: `pose_std_m = 1e200` passes `DemSigmaInputs::new`
        // and squares to `inf`; `voxel_size = 1e-45` passes `MapParams`
        // and rounds `sigma_f32` to 0.0. The `Err` arm below names what
        // happened rather than blaming the sensor: reaching this call at
        // all needs `record.surface` to be `Some` — the `let … else`
        // above — so a crossing *was* found and only its σ is
        // unreportable.

        match PositiveFinite::new(sigma_f32) {
            Ok(sigma_pf) => {
                #[allow(clippy::cast_possible_truncation)] // f32 report precision by contract
                let height = raw.height as f32;
                // Symmetric with the σ check above, and for the same
                // reason: the scan solves in f64 and reports in f32, so a
                // large-enough lattice narrows a real height to ±inf (and
                // any non-finite raw height would carry through). ±∞ m is
                // not a measurement — degrade the whole cell rather than
                // report one. The reason is *not* `NoCrossing`: the
                // crossing was found, only the report cannot carry it.
                if !height.is_finite() {
                    return DemCell::Unobserved {
                        reason: UnobservedReason::HeightNotRepresentable,
                    };
                }
                let estimate = SurfaceEstimate {
                    height,
                    sigma: sigma_pf,
                    sources: raw.sources,
                };
                if !beyond_range && age <= self.params.stale_after {
                    DemCell::Observed { estimate, age }
                } else {
                    DemCell::Stale { estimate, age }
                }
            }
            Err(_) => DemCell::Unobserved {
                reason: UnobservedReason::SigmaNotRepresentable,
            },
        }
    }

    /// Recomputes every column over the given block footprints and
    /// returns their classified cells, sorted by column. Candidate discovery
    /// traverses all allocated map blocks because `Map` exposes only a full
    /// sorted iterator; voxel scans remain limited to these footprints.
    fn recompute_footprints(&mut self, map: &Map, footprints: &BTreeSet<(i32, i32)>) -> DemPatch {
        self.voxel_size = Some(map.voxel_size());
        // `Map` exposes only a full sorted iterator, so candidate discovery
        // visits every allocated block. Keep only blocks whose (x, y)
        // footprint is dirty. `Map::iter_sorted` is lexicographic over
        // (x, y, z), so each footprint's blocks form one contiguous,
        // z-ascending run.
        let matching: Vec<(BlockId, Timestamp, &VoxelBlock)> = map
            .iter_sorted()
            .filter(|(id, _, _)| footprints.contains(&(id.x, id.y)))
            .map(|(id, meta, block)| (id, meta.last_update, block))
            .collect();

        let voxel_size = f64::from(map.voxel_size());
        let trunc = map.truncation_distance();
        let side = i64::from(VOXELS_PER_SIDE);

        let mut touched: Vec<DemColumn> = Vec::with_capacity(footprints.len().saturating_mul(64));
        let mut run_start = 0_usize;
        for &(bx, by) in footprints {
            // Advance to this footprint's run (both sequences ascend).
            while run_start < matching.len()
                && (matching[run_start].0.x, matching[run_start].0.y) < (bx, by)
            {
                run_start += 1;
            }
            let mut run_end = run_start;
            while run_end < matching.len()
                && (matching[run_end].0.x, matching[run_end].0.y) == (bx, by)
            {
                run_end += 1;
            }
            let run = &matching[run_start..run_end];
            run_start = run_end;

            // A dirty footprint with no allocated blocks (e.g. a removed
            // block) reports its columns honestly as never observed.
            for lx in 0..VOXELS_PER_SIDE as u8 {
                for ly in 0..VOXELS_PER_SIDE as u8 {
                    let column = DemColumn::new(
                        i64::from(bx) * side + i64::from(lx),
                        i64::from(by) * side + i64::from(ly),
                    );
                    let record = scan_column(run, lx, ly, voxel_size, trunc);
                    self.columns_scanned += 1;
                    self.records.insert(column, record);
                    touched.push(column);
                }
            }
        }

        // Footprints are visited in ascending (bx, by) order but global
        // column order interleaves footprints along y — sort the patch.
        touched.sort_unstable();
        let cells = touched
            .iter()
            .filter_map(|column| {
                self.records
                    .get(column)
                    .map(|record| (*column, self.classify(record)))
            })
            .collect();
        DemPatch { cells }
    }
}

impl DerivedView for DemView {
    type Output = DemPatch;

    /// Incrementally re-extracts the columns over the dirty blocks'
    /// (x, y) footprints (a dirty block anywhere in a column's stack
    /// invalidates the whole column) and returns exactly those columns'
    /// cells, sorted. Candidate discovery traverses the map's allocated
    /// blocks; clean footprints' voxels are never rescanned. Never mutates
    /// the map; reads no clock.
    fn update(&mut self, map: &Map, dirty: &DirtySet) -> DemPatch {
        let footprints: BTreeSet<(i32, i32)> = dirty.iter().map(|id| (id.x, id.y)).collect();
        if footprints.is_empty() {
            return DemPatch::default();
        }
        self.recompute_footprints(map, &footprints)
    }
}

/// Scans one column (the `(lx, ly)` lane of a z-ascending block run)
/// top-down and returns its classification-free record — the exact
/// crossing rule of the [module docs](self).
fn scan_column(
    run: &[(BlockId, Timestamp, &VoxelBlock)],
    lx: u8,
    ly: u8,
    voxel_size: f64,
    trunc: f32,
) -> ColumnRecord {
    let side = i64::from(VOXELS_PER_SIDE);
    let mut upper: Option<UpperVoxel> = None;
    let mut saw_observed = false;
    for &(id, last_update, block) in run.iter().rev() {
        for lz in (0..VOXELS_PER_SIDE as u8).rev() {
            let Some(vi) = VoxelIndex::new(lx, ly, lz) else {
                continue; // unreachable: all coordinates < 8 by loop bounds
            };
            let voxel = block.voxel(vi);
            let gz = i64::from(id.z) * side + i64::from(lz);
            if voxel.weight == 0 {
                // Unobserved voxel: it breaks vertical adjacency — no
                // crossing is ever interpolated across it.
                upper = None;
                continue;
            }
            saw_observed = true;
            if let Some(u) = &upper
                && u.gz == gz + 1
                && u.sdf > 0
                && voxel.sdf <= 0
                && let Some(surface) = surface_from_pair(u, &voxel, last_update, voxel_size, trunc)
            {
                // Topmost crossing wins: stop at the first from above.
                return ColumnRecord {
                    surface: Some(surface),
                    saw_observed: true,
                };
            }
            // (A sign-changing pair that yields no valid surface — empty
            // provenance union or a degenerate decode — is skipped and
            // the scan continues; that is corrupt data refusing to become
            // an estimate, not a gap being filled.)
            upper = Some(UpperVoxel {
                gz,
                sdf: voxel.sdf,
                m2: voxel.m2,
                weight: voxel.weight,
                sources: voxel.sources,
                last_update,
            });
        }
    }
    ColumnRecord {
        surface: None,
        saw_observed,
    }
}

/// Solves the sub-voxel crossing between two adjacent observed voxels and
/// assembles the map-derived variance terms (module docs: the lerp, its
/// Jacobian, σ_voxel and σ_interp). Returns `None` only for states no
/// scan can reach (empty provenance union, non-positive decoded span) —
/// checked, never panicking.
fn surface_from_pair(
    upper: &UpperVoxel,
    lower: &Voxel,
    lower_last_update: Timestamp,
    voxel_size: f64,
    trunc: f32,
) -> Option<RawSurface> {
    let sources = NonEmptySourceMask::new(upper.sources | lower.sources)?;
    // Decoded f32 sdf (the documented rule), then f64 arithmetic.
    let s_u = f64::from(sdf_from_fixed(upper.sdf, trunc)?);
    let s_l = f64::from(sdf_from_fixed(lower.sdf, trunc)?);
    let span = s_u - s_l;
    // upper.sdf > 0 and lower.sdf <= 0 guarantee span >= one decoded lsb;
    // the check is defence, not a reachable path.
    if !(span > 0.0 && span.is_finite()) {
        return None;
    }
    let t = s_u / span; // ∈ (0, 1]
    let z_upper = (upper.gz as f64 + 0.5) * voxel_size;
    let height = z_upper - t * voxel_size;

    // Lerp Jacobian magnitudes w.r.t. the two sdf endpoints.
    let j_u = voxel_size * (-s_l) / (span * span);
    let j_l = voxel_size * s_u / (span * span);

    // σ_interp²: uniform fixed-point quantisation, lsb²/12 per endpoint.
    let lsb = f64::from(trunc) / f64::from(SDF_FIXED_ONE);
    let var_q = lsb * lsb / 12.0;
    let var_interp = (j_u * j_u + j_l * j_l) * var_q;

    // σ_voxel²: variance of each stored mean sdf from m2 + weight.
    let var_voxel = j_u * j_u * voxel_mean_variance(upper.m2, upper.weight, trunc)
        + j_l * j_l * voxel_mean_variance(lower.m2, lower.weight, trunc);

    Some(RawSurface {
        height,
        var_voxel,
        var_interp,
        sources,
        // The older block bounds the estimate's freshness (conservative).
        last_update: upper.last_update.min(lower_last_update),
    })
}

/// Variance of a voxel's *stored mean* sdf, m²: `(m2/M2_FIXED_ONE)/W²`
/// band² (Welford sample variance `m2/W`, one more `/W` for the mean)
/// scaled by `trunc²`. `W` in integer weight units is treated as the
/// effective sample count — exact for `w_provider = 1` (module docs).
fn voxel_mean_variance(m2: u16, weight: u16, trunc: f32) -> f64 {
    if weight == 0 {
        return 0.0; // unreachable: callers only pass observed voxels
    }
    let w = f64::from(weight);
    let m2_norm = f64::from(m2) / f64::from(M2_FIXED_ONE);
    let t = f64::from(trunc);
    (m2_norm / (w * w)) * t * t
}

#[cfg(test)]
mod tests {
    use super::*;

    // Behavioural coverage lives in `tests/dem.rs`; unit tests here pin
    // the small pure helpers.

    #[test]
    fn sigma_inputs_reject_negative_and_non_finite() {
        assert!(DemSigmaInputs::new(0.0, 0.0, 0.0).is_ok());
        assert!(DemSigmaInputs::new(-1e-9, 0.0, 0.0).is_err());
        assert!(DemSigmaInputs::new(0.0, f64::NAN, 0.0).is_err());
        assert!(DemSigmaInputs::new(0.0, 0.0, f64::INFINITY).is_err());
    }

    #[test]
    fn negative_stale_after_is_rejected() {
        let params = DemViewParams {
            stale_after: Duration::from_nanos(-1),
            sigma: DemSigmaInputs::new(0.0, 0.0, 0.0).expect("valid"),
        };
        assert!(DemView::new(params, Timestamp::ORIGIN).is_err());
    }

    #[test]
    fn overflowing_positive_age_saturates_to_oldest_duration() {
        // `stale_after` at its maximum: the true age, 2^64 - 1 ns, still
        // exceeds it, so the saturated report must not read as fresh.
        for stale_after in [Duration::ZERO, Duration::from_nanos(i64::MAX)] {
            let view = DemView::new(
                DemViewParams {
                    stale_after,
                    sigma: DemSigmaInputs::new(0.0, 0.0, 0.0).expect("valid"),
                },
                Timestamp::from_nanos(i64::MAX),
            )
            .expect("valid params");
            assert_overflowing_age_is_stale(&view);
        }
    }

    fn assert_overflowing_age_is_stale(view: &DemView) {
        let record = ColumnRecord {
            surface: Some(RawSurface {
                height: 0.0,
                var_voxel: 0.0,
                var_interp: 1e-6,
                sources: NonEmptySourceMask::new(1).expect("nonempty"),
                last_update: Timestamp::from_nanos(i64::MIN),
            }),
            saw_observed: true,
        };
        assert!(matches!(
            view.classify(&record),
            DemCell::Stale { age, .. } if age == Duration::from_nanos(i64::MAX)
        ));
    }

    #[test]
    fn provenance_less_pair_yields_no_surface() {
        let upper = UpperVoxel {
            gz: 1,
            sdf: 100,
            m2: 0,
            weight: 1,
            sources: 0,
            last_update: Timestamp::ORIGIN,
        };
        let lower = Voxel {
            sdf: -100,
            weight: 1,
            ..Voxel::default()
        };
        assert_eq!(
            surface_from_pair(&upper, &lower, Timestamp::ORIGIN, 0.05, 0.2),
            None
        );
    }

    /// The report-precision half of the honesty contract, at the one
    /// function that writes a reported height.
    ///
    /// `classify` is exercised directly on a hand-built [`ColumnRecord`]
    /// so that each arm is chosen by exactly one varied quantity — the
    /// solved `f64` height — with σ, provenance and age held fixed. The
    /// *public-API* route to the same refusal (a `voxel_size` of `1e38`
    /// through `Map` → `DemView::rebuild`) is pinned end-to-end by
    /// `auga_bench::accuracy::gt_points`'s
    /// `a_dem_height_that_cannot_be_represented_is_unobserved_at_the_seam`.
    #[test]
    fn a_height_that_does_not_narrow_to_a_finite_f32_is_refused() {
        let view = DemView::new(
            DemViewParams {
                stale_after: Duration::from_secs(60),
                sigma: DemSigmaInputs::new(0.0, 0.0, 0.0).expect("finite, non-negative"),
            },
            Timestamp::ORIGIN,
        )
        .expect("valid params");
        let crossing_at = |height: f64| ColumnRecord {
            surface: Some(RawSurface {
                height,
                var_voxel: 0.0,
                // Strictly positive, as `surface_from_pair` guarantees: σ
                // is then finite and > 0, so the σ arm never fires here
                // and the height is the only thing under test.
                var_interp: 1e-6,
                sources: NonEmptySourceMask::new(0b1).expect("non-empty"),
                last_update: Timestamp::ORIGIN,
            }),
            saw_observed: true,
        };

        // Above `f32::MAX` the narrowing yields ±inf; a non-finite solved
        // height would carry through. Neither is reportable.
        for height in [
            1.0e39_f64,
            -1.0e39,
            f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ] {
            assert_eq!(
                view.classify(&crossing_at(height)),
                DemCell::Unobserved {
                    reason: UnobservedReason::HeightNotRepresentable
                },
                "{height} narrows to {} and must not be reported as a measurement",
                height as f32
            );
        }

        // Control, because a refusal that cannot succeed proves nothing:
        // the identical record one decade down is `Observed`, its height
        // finite, its σ untouched by any of this.
        for height in [1.0e38_f64, -1.0e38, 0.0, 3.402_823_4e38] {
            let cell = view.classify(&crossing_at(height));
            let DemCell::Observed { estimate, age } = cell else {
                panic!("a fresh, representable crossing is Observed, not {cell:?}");
            };
            assert!(estimate.height.is_finite(), "{}", estimate.height);
            assert!(estimate.sigma.get().is_finite() && estimate.sigma.get() > 0.0);
            assert_eq!(age, Duration::ZERO);
        }

        // The new reason does not absorb the old ones: a record with no
        // surface at all still says which kind of nothing it found.
        for (saw_observed, expected) in [
            (true, UnobservedReason::NoCrossing),
            (false, UnobservedReason::NeverObserved),
        ] {
            assert_eq!(
                view.classify(&ColumnRecord {
                    surface: None,
                    saw_observed
                }),
                DemCell::Unobserved { reason: expected }
            );
        }
    }

    /// The σ half of the same report-precision contract, at the same
    /// function — the sibling of the height test above.
    ///
    /// `classify` is driven directly on a hand-built [`ColumnRecord`] so
    /// that the arm is chosen by exactly one varied quantity — the
    /// composed variance — with the height, provenance and age held fixed
    /// and ordinary. The *public-API* routes to the same refusal are run
    /// end-to-end by `the_sigma_refusal_is_reachable_through_the_public_api`
    /// below.
    #[test]
    fn a_sigma_that_does_not_narrow_to_a_positive_finite_f32_is_refused() {
        let view = DemView::new(
            DemViewParams {
                stale_after: Duration::from_secs(60),
                sigma: DemSigmaInputs::new(0.0, 0.0, 0.0).expect("finite, non-negative"),
            },
            Timestamp::ORIGIN,
        )
        .expect("valid params");
        let crossing_with = |var_interp: f64| ColumnRecord {
            surface: Some(RawSurface {
                // Finite and ordinary, so the height check never fires and
                // σ is the only thing under test.
                height: 0.25,
                var_voxel: 0.0,
                var_interp,
                sources: NonEmptySourceMask::new(0b1).expect("non-empty"),
                last_update: Timestamp::ORIGIN,
            }),
            saw_observed: true,
        };

        // `PositiveFinite` refuses on both sides, and both sides are here:
        // a σ that narrows to `±inf` or `NaN`, and one that narrows to a
        // non-positive `0.0`. Neither is a reportable uncertainty.
        for var_total in [f64::INFINITY, f64::MAX, f64::NAN, 0.0, 1e-100] {
            assert_eq!(
                view.classify(&crossing_with(var_total)),
                DemCell::Unobserved {
                    reason: UnobservedReason::SigmaNotRepresentable
                },
                "var_total {var_total} composes a sigma the report cannot carry \
                 and must not be shipped beside a measured height"
            );
        }

        // Control, because a refusal that cannot succeed proves nothing:
        // the identical record with a representable variance is
        // `Observed`, its σ finite and strictly positive, its height
        // untouched by any of this.
        for var_total in [1e-12, 1e-6, 1.0, 1e30] {
            let cell = view.classify(&crossing_with(var_total));
            let DemCell::Observed { estimate, age } = cell else {
                panic!("a fresh crossing with a representable sigma is Observed, not {cell:?}");
            };
            assert!(estimate.sigma.get().is_finite() && estimate.sigma.get() > 0.0);
            assert_eq!(estimate.height, 0.25);
            assert_eq!(age, Duration::ZERO);
        }

        // The new reason absorbs neither neighbour. A record with no
        // surface at all still says which kind of nothing it found …
        for (saw_observed, expected) in [
            (true, UnobservedReason::NoCrossing),
            (false, UnobservedReason::NeverObserved),
        ] {
            assert_eq!(
                view.classify(&ColumnRecord {
                    surface: None,
                    saw_observed
                }),
                DemCell::Unobserved { reason: expected }
            );
        }
        // … and an unreportable *height* beside a reportable σ still
        // reports the height's own reason.
        assert_eq!(
            view.classify(&ColumnRecord {
                surface: Some(RawSurface {
                    height: 1.0e39,
                    var_voxel: 0.0,
                    var_interp: 1e-6,
                    sources: NonEmptySourceMask::new(0b1).expect("non-empty"),
                    last_update: Timestamp::ORIGIN,
                }),
                saw_observed: true,
            }),
            DemCell::Unobserved {
                reason: UnobservedReason::HeightNotRepresentable
            }
        );
        // When *both* are unreportable the σ check runs first, so σ names
        // the cell. The precedence is incidental rather than contractual;
        // it is pinned here so that reordering the two checks is visible
        // rather than silent.
        assert_eq!(
            view.classify(&crossing_with(f64::INFINITY)),
            DemCell::Unobserved {
                reason: UnobservedReason::SigmaNotRepresentable
            }
        );
        assert_eq!(
            view.classify(&ColumnRecord {
                surface: Some(RawSurface {
                    height: f64::INFINITY,
                    var_voxel: 0.0,
                    var_interp: f64::INFINITY,
                    sources: NonEmptySourceMask::new(0b1).expect("non-empty"),
                    last_update: Timestamp::ORIGIN,
                }),
                saw_observed: true,
            }),
            DemCell::Unobserved {
                reason: UnobservedReason::SigmaNotRepresentable
            }
        );
    }

    /// The σ refusal is reachable through the public API, run rather than
    /// asserted: the two configurations the classification step's own
    /// comment names, each differing from one shared control in exactly
    /// one input.
    ///
    /// **Existential.** These two configurations reach the arm. Nothing
    /// here claims they are the only ones, and nothing here claims any
    /// configuration cannot.
    #[test]
    fn the_sigma_refusal_is_reachable_through_the_public_api() {
        use auga_core::map::MapParams;

        // One observed column holding a sign change between two adjacent
        // observed voxels — a genuine crossing — at a caller-chosen voxel
        // size and caller-chosen plumbed pose σ. Fixed-point sdf is set
        // directly, so the encoding step varies with nothing.
        let cell_of = |voxel_size: f32, pose_std_m: f64| -> DemCell {
            let mut map = Map::new(MapParams {
                voxel_size,
                truncation_voxels: 4.0,
                block_capacity: 8,
                bounds: None,
            })
            .expect("finite and positive is all MapParams asks of voxel_size");
            let stamp = Timestamp::from_nanos(1_000);
            let id = BlockId::new(0, 0, 0);
            let block = map.allocate(id, stamp).expect("capacity 8");
            for (lz, sdf) in [(2_u8, 16_384_i16), (1, -16_384)] {
                let vi = VoxelIndex::new(4, 4, lz).expect("all coordinates < 8");
                block.set_voxel(
                    vi,
                    Voxel {
                        sdf,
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
                    sigma: DemSigmaInputs::new(pose_std_m, 0.0, 0.0)
                        .expect("finite and >= 0 is all DemSigmaInputs asks"),
                },
                stamp,
            )
            .expect("valid params");
            view.rebuild(&map);
            view.cell(DemColumn::new(4, 4))
                .expect("the column was extracted")
        };

        // The control: ordinary voxel size, ordinary plumbed σ. The
        // crossing is found and reported.
        let control = cell_of(0.05, 0.0);
        let DemCell::Observed { estimate, .. } = control else {
            panic!("the shared control must be a reported crossing, not {control:?}");
        };
        assert!(estimate.sigma.get() > 0.0 && estimate.sigma.get().is_finite());

        // Route 1 — `pose_std_m` differs from the control and nothing
        // else. `DemSigmaInputs::new` admits it (finite, >= 0); the
        // composition squares it, and the square overflows `f64`.
        assert!(1e200_f64.is_finite() && (1e200_f64 * 1e200_f64).is_infinite());
        assert_eq!(
            cell_of(0.05, 1e200),
            DemCell::Unobserved {
                reason: UnobservedReason::SigmaNotRepresentable
            }
        );

        // Route 2 — `voxel_size` differs from the control and nothing
        // else. `MapParams` admits it (finite, positive); every variance
        // term scales with it, and the composed σ rounds to `0.0_f32`.
        assert!(1e-45_f32.is_finite() && 1e-45_f32 > 0.0);
        assert_eq!(
            cell_of(1e-45, 0.0),
            DemCell::Unobserved {
                reason: UnobservedReason::SigmaNotRepresentable
            }
        );
    }

    #[test]
    fn interp_variance_is_strictly_positive_and_bounded() {
        let v = 0.05_f64;
        let trunc = 0.2_f32;
        for (su, sl) in [(1_i16, 0_i16), (16000, -16000), (32767, -1), (1, -32767)] {
            let upper = UpperVoxel {
                gz: 4,
                sdf: su,
                m2: 0,
                weight: 1,
                sources: 1,
                last_update: Timestamp::ORIGIN,
            };
            let lower = Voxel {
                sdf: sl,
                weight: 1,
                sources: 1,
                ..Voxel::default()
            };
            let raw =
                surface_from_pair(&upper, &lower, Timestamp::ORIGIN, v, trunc).expect("valid pair");
            assert!(raw.var_interp > 0.0);
            // Worst case is the classic voxel_size/√12 (module docs).
            assert!(raw.var_interp <= v * v / 12.0 * (1.0 + 1e-9));
        }
    }
}
