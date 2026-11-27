//! The change seam: [`ChangeDetector`] and the change-mask currency.

use crate::map::Aabb;
use crate::seam::ingest::Observation;

/// What a change detector reports for one observation.
///
/// A change detector may use this mask to skip expensive providers, inform
/// a vision-motion dynamics policy, or adjust staleness. It never writes
/// geometry by itself. There is no `Default`; use [`ChangeMask::All`]
/// when the detector cannot determine what changed. `#[non_exhaustive]`:
/// image-space regions can be represented without changing downstream matches.
///
/// **Stub:** this enum currently holds world-space regions only.
/// `auga_fusion::change::RefDiffChangeDetector` computes image-space regions
/// but reports them in its `ChangeReport` diagnostics. Consumers of
/// `ChangeMask` therefore receive world-space boxes or [`All`](Self::All).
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
/// The detector can skip expensive work and inform the vision-motion
/// dynamics policy. Its result is only a hint: it cannot create a surface,
/// claim free space or write a fused value. Real measurements perform that
/// work.
///
/// A qualified detector follows these rules:
///
/// - It uses observed illumination state, so a sun-simulator change does
///   not count as terrain change.
/// - It returns [`ChangeMask::All`] when uncertain, such as when the camera
///   moves or no reference is available. This skips the optimization safely.
/// - It stays disabled when no qualified scene imagery is available.
pub trait ChangeDetector: Send {
    /// Updates the detector with one observation and reports what changed.
    fn update(&mut self, obs: &Observation) -> ChangeMask;
}
