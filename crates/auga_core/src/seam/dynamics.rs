//! The dynamics seam: [`DynamicsPolicy`] and the exclusion currency.

use crate::map::Aabb;
use crate::time::Timestamp;

/// The context a dynamics policy evaluates at one observation instant.
///
/// **Stub:** this carries only the instant, and it still does after the
/// first policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct DynCtx {
    /// The observation instant the mask is being built for.
    pub stamp: Timestamp,
}

impl DynCtx {
    /// Creates a context for one instant. **Stub** — see the type docs.
    #[must_use]
    pub const fn new(stamp: Timestamp) -> Self {
        Self { stamp }
    }
}

/// A time-indexed volume excluded from static fusion.
///
/// While an entity occupies the volume, static updates there are masked
/// and confidently contradictory static evidence may be attenuated. The
/// volume is **not** retained as free space after the entity leaves — a
/// bucket path says where the bucket was, not where displaced material
/// ended up; deposition requires a later surface measurement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExclusionVolume {
    /// The excluded region in the `World` frame, already dilated by the
    /// configured margin for pose and hull uncertainty.
    pub volume: Aabb,
    /// Start of the interval the exclusion holds for.
    pub from: Timestamp,
    /// End of the interval the exclusion holds for.
    pub until: Timestamp,
}

/// What a dynamics policy excludes from static fusion at one instant.
///
/// A mask only ever *removes* input from the static map — it can never
/// add geometry, mark space free, or fuse an entity. There is no
/// `Default`: excluding nothing is the explicit answer of the `None`
/// policy, stated via [`DynamicsMask::empty`], never an implicit
/// fallback.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct DynamicsMask {
    exclusions: Vec<ExclusionVolume>,
}

impl DynamicsMask {
    /// A mask from explicit exclusion volumes.
    #[must_use]
    pub fn new(exclusions: Vec<ExclusionVolume>) -> Self {
        Self { exclusions }
    }

    /// The explicit "everything is static" answer of the `None` policy — a stated
    /// claim, not a default.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            exclusions: Vec::new(),
        }
    }

    /// The excluded volumes.
    #[must_use]
    pub fn exclusions(&self) -> &[ExclusionVolume] {
        &self.exclusions
    }
}

/// The dynamics seam.
///
/// DynamicsPolicy keeps application semantics outside the core.
/// What counts as a dynamic entity — mocap hulls, vision motion, nothing —
/// is deployment policy; the fusion core only ever consumes the mask.
///
/// Contract:
///
/// - Dynamic tracked bodies are **not** geometry: the policy emits
///   time-indexed exclusion volumes used to mask inputs and attenuate
///   contradictory static evidence — entities are never fused into the
///   static map, and hull sweeps never infer deposition.
/// - Entity poses are resolved at each observation's instant through the
///   pose seam; a tracking gap falls back to a configured conservative
///   hull inflation, which preserves masking safety but never authorises
///   terrain fusion.
/// - A consumer wanting the 4-D scene composes the static map with entity
///   poses itself.
pub trait DynamicsPolicy: Send {
    /// Pixels/points and time-indexed volumes to exclude from static
    /// fusion at the context's instant.
    fn mask(&mut self, ctx: &DynCtx) -> DynamicsMask;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_exposes_its_explicit_exclusion_volumes() {
        let exclusion = ExclusionVolume {
            volume: Aabb::new([-1.0, -2.0, -3.0], [1.0, 2.0, 3.0]).expect("valid bounds"),
            from: Timestamp::from_nanos(100),
            until: Timestamp::from_nanos(200),
        };
        let mask = DynamicsMask::new(vec![exclusion]);

        assert_eq!(mask.exclusions(), &[exclusion]);
        assert!(DynamicsMask::empty().exclusions().is_empty());
    }
}
