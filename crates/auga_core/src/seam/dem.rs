//! The DEM product currency: [`DemCell`], [`SurfaceEstimate`] and the
//! [`DemProduct`] that carries them across the output seam.
//!
//! These are the *currency types* of the DEM derived view — placed beside
//! the [`sink`](super::sink) seam (rather than in `auga_fusion`, which owns
//! the extraction logic) so that [`Product`](super::sink::Product) can carry
//! a DEM without the output seam depending on a backend crate.
//!
//! `DemCell` is a sum type. [`DemCell::Observed`] and [`DemCell::Stale`]
//! carry a [`SurfaceEstimate`] — height, a strictly positive finite σ and
//! non-empty source provenance — plus the estimate's age.
//! [`DemCell::Unobserved`] carries a [`UnobservedReason`] and **no height,
//! no σ and no source field at all**: the unknown cannot be encoded as a
//! plausible zero/NaN/default, and code cannot read an estimate out of an
//! unobserved cell without first matching on the variant. That structural
//! rule holds for every reason, but *unobserved* and *unknown* are not
//! coextensive: a `…NotRepresentable` reason reports evidence that **was**
//! measured and that the `f32` report cannot carry, so there is nothing
//! missing to encode rather than nothing known — read each variant's own
//! doc for which it is. Inpainting is represented by a separate labelled view,
//! never a substitute.

use std::sync::Arc;

use crate::id::ProviderId;
use crate::support::PositiveFinite;
use crate::time::Duration;

/// The identity of one DEM column: the global voxel-lattice coordinate of
/// the column's (x, y) footprint.
///
/// Coordinates are `i64` global voxel indices (block coordinate × 8 +
/// in-block index — [`BlockId::global_voxel`](crate::map::BlockId::global_voxel)),
/// so the DEM grid is exactly the map's voxel lattice seen from above. The
/// column's world-space centre is `((x + 0.5)·voxel_size, (y + 0.5)·voxel_size)`.
///
/// `Ord` is lexicographic over `(x, y)` — the deterministic iteration order
/// every DEM product uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DemColumn {
    /// Global voxel coordinate along world x.
    pub x: i64,
    /// Global voxel coordinate along world y.
    pub y: i64,
}

impl DemColumn {
    /// A column id from global voxel coordinates.
    #[must_use]
    pub const fn new(x: i64, y: i64) -> Self {
        Self { x, y }
    }
}

/// A non-empty provider provenance mask: which providers' evidence
/// contributed to a surface estimate.
///
/// ```
/// use auga_core::{NonEmptySourceMask, ProviderId};
/// assert!(NonEmptySourceMask::new(0).is_none(), "empty provenance is unrepresentable");
/// let m = NonEmptySourceMask::new(0b101).unwrap();
/// assert_eq!(m.bits(), 0b101);
/// assert!(m.contains(ProviderId::new(2)));
/// assert!(!m.contains(ProviderId::new(1)));
/// assert!(!m.contains(ProviderId::new(64)), "ids beyond the mask are never claimed");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NonEmptySourceMask(u8);

impl NonEmptySourceMask {
    /// Wraps a provider bitmask, or `None` when it is empty — there is no
    /// way to hold an estimate with no provenance.
    #[must_use]
    pub const fn new(mask: u8) -> Option<Self> {
        if mask == 0 { None } else { Some(Self(mask)) }
    }

    /// The raw bitmask (guaranteed non-zero).
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Whether the provider with this raw id contributed. Ids beyond the
    /// 8-bit mask (raw id > 7) are never claimed as contributors.
    #[must_use]
    pub fn contains(self, provider: ProviderId) -> bool {
        match u8::try_from(provider.get()) {
            Ok(bit) if bit < 8 => self.0 & (1_u8 << bit) != 0,
            _ => false,
        }
    }
}

/// A measured surface estimate for one DEM column.
///
/// Exists **only** inside [`DemCell::Observed`] / [`DemCell::Stale`] — an
/// unobserved column has no value of this type to offer. Two of the three
/// fields carry their honesty in their own types: σ is strictly positive
/// and finite ([`PositiveFinite`]), provenance is non-empty
/// ([`NonEmptySourceMask`]). The height does **not** — see its field doc
/// for where that invariant is kept instead.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceEstimate {
    /// Surface height, metres, world frame.
    ///
    /// **Finite — kept by the producer, not by the type.** `f32` admits
    /// `±inf` and `NaN`, and this field is `pub`, so nothing here refuses
    /// them; the invariant is that the extraction never writes one.
    /// `auga_fusion::dem::classify` — the only writer of this field on any
    /// path a `DemView` can reach — reports
    /// [`UnobservedReason::HeightNotRepresentable`] instead when the
    /// solved height does not narrow to a finite `f32`, exactly as it
    /// reports [`UnobservedReason::SigmaNotRepresentable`] when σ fails
    /// [`PositiveFinite`]. Code that builds a `SurfaceEstimate` by hand
    /// owes the same check.
    pub height: f32,
    /// Composed 1-σ height uncertainty, metres — the five-term composition
    /// of (`σ_voxel, σ_interp, σ_pose, σ_calib, σ_age`), never
    /// just the voxel variance. See `auga_fusion::dem` for the exact
    /// formula.
    pub sigma: PositiveFinite<f32>,
    /// Which providers' evidence supports this estimate.
    pub sources: NonEmptySourceMask,
}

/// Why a DEM column has no estimate. Carried by [`DemCell::Unobserved`]
/// **instead of** data — never alongside a default height.
///
/// `#[non_exhaustive]` allows additional reasons without breaking
/// downstream matches.
/// consumers must not assume the list is closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum UnobservedReason {
    /// No voxel in the column has ever been observed (`weight == 0`
    /// everywhere the map has storage for it).
    NeverObserved,
    /// The column holds observed voxels, but no zero crossing between two
    /// *adjacent* observed voxels exists (for example, a column with a single
    /// observed voxel).
    NoCrossing,
    /// A crossing **was** found and solved, and its height has no finite
    /// `f32` representation — so the estimate cannot be *reported*, even
    /// though the evidence for it exists.
    ///
    /// The extraction solves the crossing in `f64` and
    /// [`SurfaceEstimate::height`] is `f32`, so a column high enough on a
    /// large-enough voxel lattice narrows to `±inf`. No measurement
    /// produced `±∞ m`, so the column reports no estimate rather than
    /// shipping one. Distinct from
    /// [`Self::NoCrossing`] on purpose: nothing is missing from the
    /// *evidence* here, and a consumer that conflated the two would
    /// blame the sensor for a numeric range.
    HeightNotRepresentable,
    /// A crossing **was** found and solved, and its composed 1-σ has no
    /// strictly positive, finite `f32` representation — so the estimate
    /// cannot be *reported*, even though the evidence for it exists.
    ///
    /// Two configurations reaching this refusal, each admitted
    /// by the constructor that validates it and each re-runnable — they
    /// are examples, not an enumeration: a plumbed `pose_std_m` of
    /// `1e200`, finite and non-negative, whose **square** overflows `f64`
    /// to `inf`; and a `voxel_size` of `1e-45`, finite and positive, which
    /// rounds the composed σ to `0.0_f32`.
    ///
    /// What is refused is shipping the measured height beside a σ nothing
    /// computed, so the whole cell degrades rather
    /// than half of it. Distinct from [`Self::NoCrossing`] for the same
    /// reason as [`Self::HeightNotRepresentable`]: nothing is missing from
    /// the *evidence* here, and a consumer that conflated the two would
    /// blame the sensor for a numeric range.
    SigmaNotRepresentable,
}

/// One DEM cell — the contract the case study depends on.
///
/// The three variants are load-bearing: an estimate exists **only** on the
/// measured arms, so a consumer must pattern-match before reading a height,
/// and `Stale` is never silently promoted to `Observed`.
///
/// ```
/// use auga_core::{DemCell, UnobservedReason};
/// let cell = DemCell::Unobserved { reason: UnobservedReason::NeverObserved };
/// // No height/σ/sources can be read without matching the measured arms:
/// assert!(cell.estimate().is_none());
/// match cell {
///     DemCell::Observed { estimate, .. } | DemCell::Stale { estimate, .. } => {
///         let _ = estimate.height; // only reachable on measured variants
///     }
///     DemCell::Unobserved { reason } => {
///         assert_eq!(reason, UnobservedReason::NeverObserved);
///     }
/// }
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DemCell {
    /// A current estimate: its age is within the caller's staleness
    /// threshold.
    Observed {
        /// The measured surface estimate.
        estimate: SurfaceEstimate,
        /// Age of the evidence: extraction-time `now` minus the supporting
        /// blocks' `last_update` (caller-supplied session time — no clock).
        age: Duration,
    },
    /// The last honest estimate, older than the caller's threshold. σ
    /// includes the age term; a consumer chooses its own freshness policy
    /// instead of inheriting `auga`'s. Never reported as
    /// [`DemCell::Observed`].
    Stale {
        /// The last measured surface estimate (σ includes the age term).
        estimate: SurfaceEstimate,
        /// Age of the evidence at extraction time.
        age: Duration,
    },
    /// No estimate exists. Carries a reason and **no data fields** — code
    /// cannot read a height, σ or source mask from this variant.
    Unobserved {
        /// Why there is no estimate.
        reason: UnobservedReason,
    },
}

impl DemCell {
    /// The estimate, if this cell is measured ([`DemCell::Observed`] or
    /// [`DemCell::Stale`]); `None` for [`DemCell::Unobserved`]. The
    /// `Option` *is* the pattern match — there is no default.
    #[must_use]
    pub const fn estimate(&self) -> Option<&SurfaceEstimate> {
        match self {
            Self::Observed { estimate, .. } | Self::Stale { estimate, .. } => Some(estimate),
            Self::Unobserved { .. } => None,
        }
    }

    /// The evidence age, if this cell is measured.
    #[must_use]
    pub const fn age(&self) -> Option<Duration> {
        match self {
            Self::Observed { age, .. } | Self::Stale { age, .. } => Some(*age),
            Self::Unobserved { .. } => None,
        }
    }
}

/// Why a slice of columns is not a DEM product.
///
/// Both variants are refusals to accept a container whose *order* would
/// make the product non-deterministic or whose duplicate column
/// would make [`DemProduct::get`] answer arbitrarily. Neither is a
/// geometry error: no height is ever inspected here.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum DemProductError {
    /// A measured cell contains metadata outside the DEM contract.
    #[error("DEM cell at ({x}, {y}) has invalid observed metadata: {what}")]
    InvalidObservedCell {
        /// Global voxel x coordinate of the rejected column.
        x: i64,
        /// Global voxel y coordinate of the rejected column.
        y: i64,
        /// Invariant violated by the observed cell.
        what: &'static str,
    },
    /// A column did not follow its predecessor in ascending
    /// [`DemColumn`] order.
    #[error("DEM product columns must ascend: ({x}, {y}) does not follow its predecessor")]
    OutOfOrder {
        /// Column x of the offending entry.
        x: i64,
        /// Column y of the offending entry.
        y: i64,
    },
    /// The same column appeared twice.
    #[error("DEM product holds column ({x}, {y}) twice")]
    DuplicateColumn {
        /// Column x of the repeated entry.
        x: i64,
        /// Column y of the repeated entry.
        y: i64,
    },
}

/// A DEM as it crosses the output seam: the columns a producer is
/// reporting, each paired with its [`DemCell`], in strictly ascending
/// [`DemColumn`] order.
///
/// This is the payload of [`Product::Dem`](super::sink::Product::Dem).
///
/// # It is a container, not a second representation
///
/// Every height, σ, provenance and freshness fact remains in the
/// [`DemCell`] sum type. Consumers must match its variant to read a
/// cell. [`DemProduct::new`] checks ascending order once, rather than
/// at every use. Its [`Arc`] storage makes [`Clone`] a refcount bump
/// and prevents mutable access.
///
/// # What a sink can do with it
///
/// - Read [`cells`](Self::cells) as a sorted slice — the shape every
///   encoder in `auga_io` already takes — and [`get`](Self::get) one
///   column by binary search.
/// - Keep it. [`Clone`] is a refcount bump, not a copy of the DEM, so a
///   sink may retain the product past `emit` without doing unbounded work
///   on the caller's thread. `emit` must not block, and a deep
///   copy per emission is exactly the unbounded work that contract is
///   about.
/// - Hold it while another sink holds it. Fan-out is composition: several sinks receive `&Product` for the same DEM.
///
/// # What a sink cannot do with it
///
/// - **Mutate it.** The cells live behind an [`Arc`]; there is no
///   accessor that hands out a `&mut`, so one sink can never alter what
///   another sees.
/// - **Read a height without matching.** There is no `heights()`, no
///   `Default`, and no fill value: an absent column is absent and an
///   [`DemCell::Unobserved`] column carries no estimate.
/// - **Learn the world scale.** [`DemColumn`] is a voxel-lattice
///   coordinate; metres come from the map's voxel size, which the sink is
///   configured with (see `auga_io::ros::DemWindow`). The product does
///   not carry it, so no consumer can silently assume one.
/// - **Learn the time.** The session instant is [`Sink::emit`](super::sink::Sink::emit)'s
///   own `t` argument, never a field here.
///
/// An **empty** product is legal and means "no column is being reported"
/// — what `auga_fusion`'s incremental extraction returns for an empty
/// dirty set. It is not a default DEM; there is no `Default` impl.
///
/// ```
/// use auga_core::{DemCell, DemColumn, DemProduct, UnobservedReason};
///
/// let cells = vec![
///     (DemColumn::new(0, 0), DemCell::Unobserved { reason: UnobservedReason::NeverObserved }),
///     (DemColumn::new(0, 1), DemCell::Unobserved { reason: UnobservedReason::NoCrossing }),
/// ];
/// let dem = DemProduct::new(cells).unwrap();
/// assert_eq!(dem.len(), 2);
/// assert!(dem.get(DemColumn::new(0, 1)).is_some());
/// assert!(dem.get(DemColumn::new(9, 9)).is_none(), "an absent column has no value");
/// // Cloning shares the cells rather than copying them.
/// assert_eq!(dem.clone(), dem);
///
/// // Order and uniqueness are checked, not assumed.
/// let unsorted = vec![
///     (DemColumn::new(1, 0), DemCell::Unobserved { reason: UnobservedReason::NoCrossing }),
///     (DemColumn::new(0, 0), DemCell::Unobserved { reason: UnobservedReason::NoCrossing }),
/// ];
/// assert!(DemProduct::new(unsorted).is_err());
/// // An empty product is legal: no column is being reported.
/// assert!(DemProduct::new(Vec::new()).unwrap().is_empty());
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct DemProduct {
    /// Strictly ascending by column; never empty of meaning, only of
    /// columns.
    // Retain the caller's Vec allocation. Converting Vec<T> to Arc<[T]>
    // allocates and copies a second input-sized buffer.
    cells: Arc<Vec<(DemColumn, DemCell)>>,
}

impl DemProduct {
    /// A DEM product from cells in strictly ascending [`DemColumn`] order.
    ///
    /// # Errors
    ///
    /// [`DemProductError::OutOfOrder`] when a column does not follow its
    /// predecessor; [`DemProductError::DuplicateColumn`] when a column
    /// repeats. The input is neither sorted nor de-duplicated on the
    /// caller's behalf — a producer that emitted them out of order has a
    /// determinism defect, and quietly sorting would hide it.
    pub fn new(cells: Vec<(DemColumn, DemCell)>) -> Result<Self, DemProductError> {
        let mut previous: Option<DemColumn> = None;
        for (column, _) in &cells {
            if let Some(p) = previous {
                if *column == p {
                    return Err(DemProductError::DuplicateColumn {
                        x: column.x,
                        y: column.y,
                    });
                }
                if *column < p {
                    return Err(DemProductError::OutOfOrder {
                        x: column.x,
                        y: column.y,
                    });
                }
            }
            previous = Some(*column);
        }
        for (column, cell) in &cells {
            if let DemCell::Observed { estimate, age } | DemCell::Stale { estimate, age } = cell {
                if !estimate.height.is_finite() {
                    return Err(DemProductError::InvalidObservedCell {
                        x: column.x,
                        y: column.y,
                        what: "height must be finite",
                    });
                }
                if age.as_nanos() < 0 {
                    return Err(DemProductError::InvalidObservedCell {
                        x: column.x,
                        y: column.y,
                        what: "age must be non-negative",
                    });
                }
            }
        }
        Ok(Self {
            cells: Arc::new(cells),
        })
    }

    /// The cells, in ascending [`DemColumn`] order.
    #[must_use]
    pub fn cells(&self) -> &[(DemColumn, DemCell)] {
        self.cells.as_ref()
    }

    /// The cell for `column`, if this product reports it. `None` means
    /// *not reported* — never a default cell.
    #[must_use]
    pub fn get(&self, column: DemColumn) -> Option<&DemCell> {
        let index = self.cells.binary_search_by_key(&column, |(c, _)| *c).ok()?;
        self.cells.get(index).map(|(_, cell)| cell)
    }

    /// Number of reported columns.
    #[must_use]
    pub fn len(&self) -> usize {
        self.cells.len()
    }

    /// Whether this product reports no column at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_mask_is_unrepresentable() {
        assert_eq!(NonEmptySourceMask::new(0), None);
        for bit in 0..8_u8 {
            let m = NonEmptySourceMask::new(1 << bit).expect("non-zero");
            assert!(m.contains(ProviderId::new(u32::from(bit))));
        }
    }

    #[test]
    fn out_of_mask_provider_is_never_claimed() {
        let m = NonEmptySourceMask::new(0xFF).expect("non-zero");
        assert!(!m.contains(ProviderId::new(8)));
        assert!(!m.contains(ProviderId::new(u32::MAX)));
    }

    #[test]
    fn unobserved_yields_no_estimate_and_no_age() {
        let cell = DemCell::Unobserved {
            reason: UnobservedReason::NoCrossing,
        };
        assert!(cell.estimate().is_none());
        assert!(cell.age().is_none());
    }

    #[test]
    fn observed_and_stale_cells_expose_their_estimate_and_age() {
        let estimate = SurfaceEstimate {
            height: 12.5,
            sigma: PositiveFinite::new(0.25_f32).expect("positive"),
            sources: NonEmptySourceMask::new(0b10).expect("non-empty"),
        };
        let observed = DemCell::Observed {
            estimate,
            age: Duration::from_millis(3),
        };
        let stale = DemCell::Stale {
            estimate,
            age: Duration::from_secs(9),
        };

        assert_eq!(observed.estimate(), Some(&estimate));
        assert_eq!(observed.age(), Some(Duration::from_millis(3)));
        assert_eq!(stale.estimate(), Some(&estimate));
        assert_eq!(stale.age(), Some(Duration::from_secs(9)));
    }

    fn unobserved() -> DemCell {
        DemCell::Unobserved {
            reason: UnobservedReason::NeverObserved,
        }
    }

    fn measured(height: f32) -> DemCell {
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
    fn a_product_refuses_columns_that_do_not_ascend() {
        // Lexicographic over (x, y): (1, 0) precedes (0, 9).
        let out_of_order = vec![
            (DemColumn::new(1, 0), unobserved()),
            (DemColumn::new(0, 9), unobserved()),
        ];
        assert_eq!(
            DemProduct::new(out_of_order),
            Err(DemProductError::OutOfOrder { x: 0, y: 9 })
        );
        // ... and the same pair in ascending order is accepted, so the
        // refusal is about the order and not about the columns.
        let ascending = vec![
            (DemColumn::new(0, 9), unobserved()),
            (DemColumn::new(1, 0), unobserved()),
        ];
        assert_eq!(DemProduct::new(ascending).expect("ascending").len(), 2);
    }

    #[test]
    fn a_product_refuses_a_repeated_column() {
        let repeated = vec![
            (DemColumn::new(4, 4), measured(1.0)),
            (DemColumn::new(4, 4), measured(2.0)),
        ];
        assert_eq!(
            DemProduct::new(repeated),
            Err(DemProductError::DuplicateColumn { x: 4, y: 4 })
        );
    }

    #[test]
    fn an_absent_column_has_no_cell_and_a_present_one_is_found_by_search() {
        let dem = DemProduct::new(vec![
            (DemColumn::new(-3, 7), measured(0.25)),
            (DemColumn::new(0, 0), unobserved()),
            (DemColumn::new(2, -1), measured(0.5)),
        ])
        .expect("ascending");
        assert_eq!(dem.len(), 3);
        assert!(!dem.is_empty());
        assert_eq!(
            dem.cells(),
            &[
                (DemColumn::new(-3, 7), measured(0.25)),
                (DemColumn::new(0, 0), unobserved()),
                (DemColumn::new(2, -1), measured(0.5)),
            ]
        );
        // Every present column resolves to its own cell — binary search
        // over a signed lattice, checked at both ends and the middle.
        for (column, expected) in dem.cells() {
            assert_eq!(dem.get(*column), Some(expected));
        }
        assert_eq!(dem.get(DemColumn::new(-4, 7)), None);
        assert_eq!(dem.get(DemColumn::new(1, 0)), None);
        assert_eq!(dem.get(DemColumn::new(9, 9)), None);
        // No height is readable from the unobserved column.
        assert!(
            dem.get(DemColumn::new(0, 0))
                .expect("present")
                .estimate()
                .is_none()
        );
    }

    #[test]
    fn an_empty_product_is_legal_and_reports_nothing() {
        let dem = DemProduct::new(Vec::new()).expect("an empty patch is a real patch");
        assert!(dem.is_empty());
        assert_eq!(dem.len(), 0);
        assert_eq!(dem.cells(), &[]);
        assert_eq!(dem.get(DemColumn::new(0, 0)), None);
    }

    #[test]
    fn cloning_a_product_shares_the_cells_rather_than_copying_them() {
        let dem = DemProduct::new(vec![(DemColumn::new(0, 0), measured(1.5))]).expect("ascending");
        let copy = dem.clone();
        assert_eq!(copy, dem);
        // The clone is the *same* buffer, which is what makes retaining a
        // product cheap enough for a non-blocking `emit`.
        assert!(std::ptr::eq(
            std::ptr::from_ref::<[(DemColumn, DemCell)]>(dem.cells()),
            std::ptr::from_ref::<[(DemColumn, DemCell)]>(copy.cells()),
        ));
    }

    #[test]
    fn product_retains_input_cell_allocation_and_rejects_invalid_measurements() {
        let cells = vec![(DemColumn::new(0, 0), measured(1.5))];
        let input_ptr = cells.as_ptr();
        let dem = DemProduct::new(cells).expect("valid cell");
        assert_eq!(dem.cells().as_ptr(), input_ptr);

        let negative_age = DemCell::Observed {
            estimate: SurfaceEstimate {
                height: 1.0,
                sigma: PositiveFinite::new(0.1).expect("positive"),
                sources: NonEmptySourceMask::new(1).expect("source"),
            },
            age: Duration::from_nanos(-1),
        };
        assert!(matches!(
            DemProduct::new(vec![(DemColumn::new(0, 0), negative_age)]),
            Err(DemProductError::InvalidObservedCell {
                what: "age must be non-negative",
                ..
            })
        ));
        assert!(matches!(
            DemProduct::new(vec![(DemColumn::new(0, 0), measured(f32::NAN))]),
            Err(DemProductError::InvalidObservedCell {
                what: "height must be finite",
                ..
            })
        ));
        // A finite σ whose square overflows f32 is still a valid estimate at
        // the seam: only an encoding that stores σ² (the ROS `variance`
        // layer) has to refuse it, and that is the encoder's decision.
        let huge_sigma = DemCell::Observed {
            estimate: SurfaceEstimate {
                height: 1.0,
                sigma: PositiveFinite::new(f32::MAX).expect("positive finite sigma"),
                sources: NonEmptySourceMask::new(1).expect("source"),
            },
            age: Duration::ZERO,
        };
        assert!(DemProduct::new(vec![(DemColumn::new(0, 0), huge_sigma)]).is_ok());
    }
}
