//! The DEM product currency: [`DemCell`] and [`SurfaceEstimate`].
//!
//! These are the *currency types* of the DEM derived view — placed beside
//! the [`sink`](super::sink) seam (rather than in `auga_fusion`, which owns
//! the extraction logic) so that [`Product`](super::sink::Product) can later
//! carry a DEM without the output seam depending on a backend crate.
//!
//! `DemCell` is a sum type. [`DemCell::Observed`] and [`DemCell::Stale`]
//! carry a [`SurfaceEstimate`] — height, a strictly positive finite σ and
//! non-empty source provenance — plus the estimate's age.
//! [`DemCell::Unobserved`] carries a [`UnobservedReason`] and **no height,
//! no σ and no source field at all**: the unknown cannot be encoded as a
//! plausible zero/NaN/default, and code cannot read an estimate out of an
//! unobserved cell without first matching on the variant. Any future
//! inpainting is a separate, labelled view — never a substitute.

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
/// unobserved column has no value of this type to offer. All three fields
/// carry their honesty in their types: σ is strictly positive and finite,
/// provenance is non-empty.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceEstimate {
    /// Surface height, metres, world frame.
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
}
