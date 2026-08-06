//! The change seam: [`ChangeDetector`] and the change-mask currency.

use crate::map::Aabb;
use crate::seam::ingest::Observation;

/// What a change detector reports for one observation.
///
/// A **hint**, nothing more: it may gate expensive providers, feed a
/// vision-motion dynamics policy and sharpen the staleness rule, but it
/// must never by itself write geometry. There is no `Default`; the
/// safe degraded answer is stated explicitly as [`ChangeMask::All`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ChangeMask {
    /// Everything may have changed — the correct degraded answer (e.g. a
    /// moving camera), merely forfeiting the optimisation.
    All,
    /// Only these world-space regions changed since the last integration.
    Regions(Vec<Aabb>),
}

/// The change seam.
///
/// Change detection gates expensive work and feeds the
/// vision-motion dynamics policy — and it must stay a **hint that never
/// writes geometry**. No code path may turn a [`ChangeMask`] into a
/// surface, a free-space claim or a fused value; it only ever gates or
/// suspends work that real measurements then perform.
///
/// Contract:
///
/// - Illumination-aware: an illumination change (the sun-sim moving) is
///   not terrain change; the detector keys off the observed illumination
///   state.
/// - Degrades safely: when unsure — moving camera, no reference — the
///   answer is [`ChangeMask::All`], which is correct and merely forfeits
///   the optimisation.
/// - Disabled — not simulated — when no qualified scene imagery exists.
pub trait ChangeDetector: Send {
    /// Updates the detector with one observation and reports what changed.
    fn update(&mut self, obs: &Observation) -> ChangeMask;
}
