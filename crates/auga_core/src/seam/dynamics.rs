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

/// The Q0.16 identity, `2^16`: an occupied-weight factor of this value
/// leaves a weight unchanged.
const OCCUPIED_WEIGHT_ONE_Q16: u32 = 1 << 16;

/// What a dynamics policy excludes from static fusion at one instant.
///
/// A mask only ever *removes* input from the static map — it can never
/// add geometry, mark space free, or fuse an entity. There is no
/// `Default`: excluding nothing is the explicit answer of the `None`
/// policy, stated via [`DynamicsMask::empty`], never an implicit
/// fallback.
///
/// The mask carries one factor, not one per
/// volume, because a policy computes one factor per evaluation; a
/// per-volume factor would invent a distinction no producer makes. The
/// factor never exceeds the identity, 65,536, so a mask can lower a weight
/// and never raise it. [`new`](Self::new) and [`empty`](Self::empty) carry
/// the identity, so a mask built without stating a factor attenuates
/// nothing; [`with_occupied_weight_q16`](Self::with_occupied_weight_q16)
/// states one.
///
/// ```
/// use auga_core::DynamicsMask;
///
/// # fn main() -> Result<(), auga_core::DynamicsMaskError> {
/// assert_eq!(DynamicsMask::empty().occupied_weight_q16(), 65_536);
/// let halved = DynamicsMask::empty().with_occupied_weight_q16(32_768)?;
/// assert_eq!(halved.occupied_weight_q16(), 32_768);
/// assert!(DynamicsMask::empty().with_occupied_weight_q16(65_537).is_err());
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct DynamicsMask {
    exclusions: Vec<ExclusionVolume>,
    occupied_weight_q16: u32,
}

impl DynamicsMask {
    /// A mask from explicit exclusion volumes, with the neutral
    /// occupied-weight factor (65,536: weights inside a volume are left
    /// unchanged).
    #[must_use]
    pub fn new(exclusions: Vec<ExclusionVolume>) -> Self {
        Self {
            exclusions,
            occupied_weight_q16: OCCUPIED_WEIGHT_ONE_Q16,
        }
    }

    /// The explicit "everything is static" answer of the `None` policy — a stated
    /// claim, not a default. Its factor is the neutral
    /// 65,536.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            exclusions: Vec::new(),
            occupied_weight_q16: OCCUPIED_WEIGHT_ONE_Q16,
        }
    }

    /// The same mask with the Q0.16 occupied-weight factor `q16`: `0`
    /// suppresses a static update inside an active exclusion entirely,
    /// 65,536 leaves it unchanged.
    ///
    /// # Errors
    ///
    /// [`DynamicsMaskError::OccupiedWeightAboveOne`] if `q16` exceeds
    /// 65,536: attenuation never amplifies a weight.
    pub fn with_occupied_weight_q16(mut self, q16: u32) -> Result<Self, DynamicsMaskError> {
        if q16 > OCCUPIED_WEIGHT_ONE_Q16 {
            return Err(DynamicsMaskError::OccupiedWeightAboveOne { q16 });
        }
        self.occupied_weight_q16 = q16;
        Ok(self)
    }

    /// The excluded volumes.
    #[must_use]
    pub fn exclusions(&self) -> &[ExclusionVolume] {
        &self.exclusions
    }

    /// The Q0.16 factor applied to a static observation's weight inside an
    /// active exclusion of this mask, `0..=65_536`.
    #[must_use]
    pub fn occupied_weight_q16(&self) -> u32 {
        self.occupied_weight_q16
    }
}

/// A refused [`DynamicsMask`] attenuation factor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum DynamicsMaskError {
    /// The occupied-weight factor exceeds the Q0.16 identity, 65,536.
    #[error(
        "occupied weight factor {q16} exceeds the Q0.16 identity 65536 (attenuation never amplifies)"
    )]
    OccupiedWeightAboveOne {
        /// The refused factor.
        q16: u32,
    },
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
///   pose seam. **Masking safety is conditional**: a mask covers an
///   entity only where pose coverage is valid and the entity's declared
///   motion bound holds, so a tracking gap — a dropout, or motion that
///   falsifies the declared envelope — can leave an entity unmasked.
///   Nothing about a gap ever authorises terrain fusion.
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

    fn one_volume() -> Vec<ExclusionVolume> {
        vec![ExclusionVolume {
            volume: Aabb::new([0.0; 3], [1.0; 3]).expect("valid bounds"),
            from: Timestamp::from_nanos(0),
            until: Timestamp::from_nanos(10),
        }]
    }

    #[test]
    fn the_occupied_weight_factor_is_neutral_by_default() {
        assert_eq!(
            DynamicsMask::new(one_volume()).occupied_weight_q16(),
            65_536
        );
        assert_eq!(DynamicsMask::empty().occupied_weight_q16(), 65_536);
    }

    #[test]
    fn a_stated_occupied_weight_factor_is_preserved() {
        for q16 in [0, 1, 32_768, 65_535, 65_536] {
            let mask = DynamicsMask::new(one_volume())
                .with_occupied_weight_q16(q16)
                .expect("a factor within the Q0.16 identity is accepted");
            assert_eq!(mask.occupied_weight_q16(), q16);
            // The volumes are untouched by stating a factor.
            assert_eq!(mask.exclusions(), one_volume().as_slice());
        }
    }

    #[test]
    fn an_amplifying_occupied_weight_factor_is_refused() {
        for q16 in [65_537, u32::MAX] {
            let refused = DynamicsMask::empty().with_occupied_weight_q16(q16);
            assert_eq!(
                refused,
                Err(DynamicsMaskError::OccupiedWeightAboveOne { q16 })
            );
        }
        assert_eq!(
            DynamicsMaskError::OccupiedWeightAboveOne { q16: 65_537 }.to_string(),
            "occupied weight factor 65537 exceeds the Q0.16 identity 65536 (attenuation never \
             amplifies)"
        );
    }
}
