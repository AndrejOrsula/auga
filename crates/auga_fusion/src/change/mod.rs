//! # What this is
//!
//! A prototype implementation of the frozen
//! [`ChangeDetector`](auga_core::ChangeDetector) seam:
//! [`RefDiffChangeDetector`] keeps one reference image per camera, normalises
//! each new frame against it photometrically, and reports the world-space
//! boxes that still differ as
//! [`ChangeMask::Regions`](auga_core::ChangeMask::Regions). It is a prototype whose detection quality is measured in
//! `tests/change.rs`; it is not a production detector.
//!
//! # It is a hint. It never writes geometry
//!
//! Nothing in this module produces a surface, a height, a free-space claim,
//! an SDF value, a weight or a [`DemCell`](auga_core::DemCell). The only
//! value that leaves it is a [`ChangeMask`](auga_core::ChangeMask) — a set of
//! world boxes that *may* need re-measuring — plus the [`ChangeReport`]
//! diagnostics. It holds no `&mut Map`, calls nothing in [`crate::cpu`],
//! [`crate::dem`] or [`crate::alloc`], and no fusion path calls into it.
//!
//! # The algorithm, and why it is illumination-robust *by construction*
//!
//! Per update, over the usable (non-saturated) pixels of the reference and
//! the current frame:
//!
//! 1. **Photometric normalisation.** Fit the global affine intensity
//!    transform `cur ≈ a·ref + b` (`a > 0`) that best explains the new frame,
//!    robustly (three trimmed re-fits driven by the residual MAD) so that a
//!    genuinely changed minority of pixels cannot drag the fit. The fit is
//!    computed from an exact 256×256 joint histogram of `(ref, cur)` values,
//!    so every moment is an exact integer sum and the result does not depend
//!    on pixel visit order.
//! 2. **Residual.** `r = |cur − (a·ref + b)| / a`, i.e. expressed in
//!    *reference* grey levels so one threshold means the same thing at every
//!    light level.
//! 3. **Aggregate and threshold.** Box-mean `r` over a small window and
//!    compare against `max(threshold, q)` where `q = ½·(1 + 1/a)` is the
//!    worst-case round-off of the two 8-bit encodings.
//! 4. **Group.** 8-connected components of the flagged mask, components
//!    below [`ChangeConfig::min_region_pixels`] dropped as speckle, each
//!    surviving component's image bounding box lifted to a world
//!    [`Aabb`](auga_core::map::Aabb) through the fixed camera model and a
//!    configured ground-elevation band.
//!
//! # What the invariance is — and what it is not
//!
//! **Structural, not tuned:** step 1 removes *exactly* the family
//! `I ↦ a·I + b` with `a > 0` **in the encoded (8-bit) domain**, so an
//! illumination change whose effect on the image is a global gain and/or
//! offset — the sun-sim dimming, an exposure or black-level change, a uniform
//! irradiance change — is subtracted before anything is thresholded.
//!
//! The residual it leaves is **not** mathematically zero, and saying so would
//! overclaim. Both frames are quantised to 8 bits before the fit ever sees
//! them, so what survives step 1 is round-off, bounded by `q = ½·(1 + 1/a)`
//! — which is exactly why step 3 thresholds against `max(threshold, q)` rather
//! than against `threshold`. The result is *better* than the idealisation
//! suggests: measured on the committed `bed` group with the floor forced to
//! zero, gains ×0.90 / ×0.75 / ×0.50 / ×0.25 still report **no regions at
//! all**, and only the ×0.10 extreme needs the floor. The affine fit carries
//! the sweep on its own down to 25 % light.
//!
//! Three things are outside the family and are **not** removed:
//!
//! * a *spatially varying* illumination change — the light **moves**, so
//!   shading directions and shadows move. Synthetic fixture output: 0.05 m of spot
//!   translation is absorbed, 0.20 m (1.6°) produces false regions, 0.60 m
//!   and beyond degrade to [`ChangeMask::All`](auga_core::ChangeMask::All).
//! * *specular scene content* — a metallic body's shading does not follow a
//!   global intensity law even when the light only dims. Observed in the synthetic
//!   committed `rover` group (the same pure-gain sweep, same optics, with the
//!   metallic rover in frame): **0.000 / 0.825 / 1.497 / 5.046 / 8.749 %** of
//!   the frame falsely flagged at ×0.90 / ×0.75 / ×0.50 / ×0.25 / ×0.10.
//!   **Where those false positives sit is two-regime**, and the two regimes
//!   have opposite consequences for a would-be known-rover mask: down to
//!   ×0.50 — the ×0.50 case included — **every** flagged pixel is on the
//!   metal (228 of 228, 414 of 414), so masking the rover would suppress all
//!   of them; at ×0.25 and ×0.10 only 957 of 1395 and 995 of 2419 are, i.e.
//!   **31 % and 59 % of the flagged area is bed**, and masking the rover would
//!   leave it. The comparison is against every pixel showing `Rover_Mat`, from
//!   the renderer's Material Index pass, not against an elevation threshold.
//!
//! So the honest statement of the invariance is: **exact for a global affine
//! intensity transform in the encoded domain, on an unclipped, non-specular
//! frame.** It is not a property of the imager's response alone. The numbers
//! are reported in `tests/change.rs`.
//!
//! # Disclosed residual: `IlluminationSample` carries no state
//!
//! [`IlluminationSample`](auga_core::seam::ingest::IlluminationSample)
//! is an empty stub, and the interface has no `LightState` type. The
//! detector therefore cannot receive an observed illumination state.
//! This prototype achieves illumination robustness intrinsically, from image
//! content. A [`Payload::Illumination`](auga_core::seam::ingest::Payload)
//! observation is accepted and ignored because it carries no fields to
//! key on; like any observation without scene imagery, it yields
//! [`ChangeMask::All`](auga_core::ChangeMask::All).
//!
//! # Degrades safely
//!
//! Every "unsure" answer is [`ChangeMask::All`](auga_core::ChangeMask::All) —
//! correct, merely forfeiting the optimisation. See
//! [`DegradeReason`] for the exhaustive list of triggers.

mod camera;
mod detector;
mod photometric;
mod regions;

pub use camera::{FixedCameraModel, GroundBand};
pub use detector::{ChangeConfig, ChangeReport, DegradeReason, RefDiffChangeDetector};
pub use photometric::AffineFit;
pub use regions::ImageBox;

/// Errors from constructing a change detector or its inputs.
///
/// Manual `Display`/`Error` impls — `auga_fusion` deliberately adds no
/// dependency of its own beyond `auga_core` (matching
/// [`DemError`](crate::dem::DemError)).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ChangeError {
    /// A construction parameter was out of range, non-finite or
    /// inconsistent. `what` names the offending parameter.
    InvalidParams {
        /// Which parameter, and what was expected of it.
        what: &'static str,
    },
}

impl core::fmt::Display for ChangeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidParams { what } => write!(f, "invalid change-detector parameters: {what}"),
        }
    }
}

impl core::error::Error for ChangeError {}
