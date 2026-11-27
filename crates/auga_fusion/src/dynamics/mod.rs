//! Time-indexed exclusions for tracked bodies, built from configured hulls
//! and pose history.
//!
//! # Outputs
//!
//! A tracked hull is input to a [`DynamicsPolicy`](auga_core::DynamicsPolicy). This module
//! produces exclusion volumes, attenuation factors for static observations,
//! and render geometry that includes placement uncertainty:
//!
//! 1. [`ExclusionVolume`]s carried by [`HullExclusion`] — one per hull per
//!    covered sub-step, each with its own `[from, until]` interval;
//! 2. an **attenuation currency** — [`HullMask::weight_factor_q16`], the
//!    Q0.16 factor an incoming static observation's weight is multiplied
//!    by, in the same fixed-point arithmetic as [`crate::response`];
//! 3. **uncertainty-bearing render geometry** ([`HullRender`]) for a later
//!    consumer; [`render::render_hulls`] takes `&[Hull]`, places them itself,
//!    and adds no sweep dilation.
//!
//! The report also lists windows the policy could not cover
//! ([`HullMask::uncovered`]), including [`PoseError::Gap`](auga_core::PoseError::Gap) refusals.
//!
//! These outputs do not create heights, signed distances, geometry evidence,
//! DEM cells, voxels, free-space claims, or deposition inferences. The swept
//! path is not retained after an entity leaves. Outside every emitted
//! `[from, until]`, the attenuation factor is exactly
//! [`RESP_ONE`](crate::response::RESP_ONE), so static fusion uses its existing
//! evidence.
//!
//! # A hull is not terrain
//!
//! A [`HullMask`] cannot be converted into geometry evidence, and a
//! [`HullRender`] cannot be converted into a [`DemCell`](auga_core::DemCell). The examples below
//! show both rejected conversions. The compiling example confirms the source
//! and target types are available in scope.
//!
//! ```
//! use auga_core::{DemCell, GeometryObs};
//! use auga_fusion::dynamics::HullMask;
//!
//! # fn main() -> Result<(), Box<dyn core::error::Error>> {
//! let mask = HullMask::empty();
//! assert!(mask.exclusions().is_empty());
//! assert!(mask.renders().is_empty());
//! // Both target types resolve in this scope, so neither snippet below can
//! // be failing merely because a name is unknown. Naming them is all that
//! // is needed — and all that is claimed: the snippets below do not
//! // construct one either.
//! let _: Option<GeometryObs> = None;
//! let _: Option<DemCell> = None;
//! # Ok(())
//! # }
//! ```
//!
//! ```compile_fail,E0277
//! use auga_core::GeometryObs;
//! use auga_fusion::dynamics::HullMask;
//!
//! fn evidence(mask: HullMask) -> GeometryObs {
//!     mask.into()
//! }
//! ```
//!
//! …and neither does turning the render geometry into a DEM cell:
//!
//! ```compile_fail,E0277
//! use auga_core::DemCell;
//! use auga_fusion::dynamics::HullRender;
//!
//! fn cell(render: HullRender) -> DemCell {
//!     render.into()
//! }
//! ```
//!
//! # The seam, and why nothing in `auga_core` had to move
//!
//! [`DynamicsPolicy::mask`](auga_core::DynamicsPolicy::mask) reads `ctx.stamp`. [`MocapHull`] borrows its hull
//! set and [`PoseBuffer`](auga_core::PoseBuffer) and stores only the last evaluated instant. The
//! frozen [`DynamicsMask`] carries exclusion volumes and the per-mask
//! occupied-weight factor from [`HullPolicyParams::occupied_weight_q16`]; it
//! does not carry coverage status, gap reasons, or render geometry. Read those
//! details through [`MocapHull::plan`] or [`MocapHull::mask_detailed`].
//!
//! # Sub-stepping
//!
//! The policy divides `[from, until]` into [`SubStepPlan`] intervals no longer
//! than [`HullPolicyParams::max_substep`]. It places each hull at every
//! boundary with [`Hull::place_at`](auga_core::hull::Hull::place_at) and a fresh [`PoseBuffer::at`](auga_core::PoseBuffer::at) query.
//! For each sub-step it emits one exclusion per hull only when interval
//! assessment succeeds, both boundary poses are available, and the bounds are
//! representable.
//!
//! A sub-step's volume must contain the hull at every instant *inside* the
//! sub-step, not only at its two boundaries. Let `e` be the nearer
//! boundary to `t`, so `|t − e| ≤ h/2`. For a point `p` fixed in the body
//! frame with `|p| ≤ reach`,
//!
//! ```text
//! |T(t)·p − T(e)·p| ≤ |Δtranslation| + δθ·|p| ≤ (v_max + ω_max·reach)·|t − e|
//! ```
//!
//! — the same inequality [`InflationPolicy::inflation_for`](auga_core::hull::InflationPolicy::inflation_for) is built on,
//! with the buffer's **declared motion envelope**
//! ([`PoseBuffer::max_speed`](auga_core::PoseBuffer::max_speed), [`PoseBuffer::max_angular_rate`](auga_core::PoseBuffer::max_angular_rate)) in place
//! of σ. So dilating the union of the two boundary placements by
//! `(v_max + ω_max·max_reach)·h/2` — [`HullExclusion::bridge_m`] — makes
//! the sub-step volume a superset of the hull at every instant it covers,
//! **wherever the declared envelope holds across the whole sub-step**.
//!
//! The policy asks [`PoseBuffer::assess_interval`](auga_core::PoseBuffer::assess_interval)
//! about every sub-step.
//! Only [`IntervalAssessment::Assessed`](auga_core::IntervalAssessment::Assessed)
//! with both boundary placements and representable bounds produces a volume.
//! All other answers produce an [`UncoveredWindow`]. An assessment refusal
//! takes precedence over a placement refusal; future assessment variants
//! refuse the bound too. `Assessed` means sampled consistency, never proof
//! of continuous motion.
//!
//! Exact-sample queries through `at()` do not check motion between samples.
//! The interval assessment catches samples that falsify the declared bound,
//! including falsification inside a sub-step. The bridge dilation is
//! `(v_max + ω_max·max_reach)·h/2`, where `h` is the sub-step duration.
//!
//! # Tracking gaps
//!
//! [`PoseBuffer::at`](auga_core::PoseBuffer::at) returns no pose across a [`PoseError::Gap`](auga_core::PoseError::Gap), so the
//! policy never derives an exclusion from a pose interpolated across a gap.
//! With [`GapPolicy::DropCoverage`], it emits no volume for that body and
//! reports the window and refusal reason in [`HullMask::uncovered`].
//!
//! An uncovered window provides no attenuation, while the entity may still
//! be physically present. Returns from a sensor that observes it can therefore
//! enter static fusion as terrain unless the consumer handles the report. The mask
//! excludes geometry that requires the body's pose, but cannot remove
//! evidence from sensors that do not require it. Each [`UncoveredWindow`]
//! identifies the body, interval, and refusal reason.
//!
//! The CPU masked integrator and GPU suppression preflight skip whole
//! observations stamped in a reported window. Because the window has no
//! spatial region, they can also discard unrelated evidence at that instant.
//! The frozen seam does not apply this suppression. The policy reports lost
//! coverage; it cannot make a volume safe when the declared envelope was
//! falsified or could not be assessed.
//!
//! A mask covers an entity only while pose coverage is valid and the declared
//! motion bound holds; a gap can leave the entity unmasked.
//!
//! # Attenuation and contradiction decay
//!
//! [`HullMask::weight_factor_q16`] scales the incoming observation weight
//! `w` inside an active exclusion using [`apply_factor_q16`](crate::response::apply_factor_q16),
//! the same primitive used by `r(age)`. Contradiction decay instead
//! scales stored weight `W` after a confident sign flip. This module does not
//! call [`decay_weight`](crate::response::decay_weight) or alter stored weight.
//!
//! The default [`HullPolicyParams::SUPPRESS`] factor is `0`, so
//! [`fuse_voxel`](crate::cpu::fuse_voxel) leaves the previous voxel unchanged
//! when an observation lands inside an exclusion. Outside every emitted
//! `[from, until]`, the factor is [`RESP_ONE`](crate::response::RESP_ONE),
//! whose weight application is the identity.

mod mask;
mod policy;
pub mod render;
mod substep;

pub use mask::{HullExclusion, HullMask, HullRender, UncoveredReason, UncoveredWindow};
pub use policy::{GapPolicy, HullPolicyParams, MocapHull};
pub use substep::SubStepPlan;

use auga_core::{DynamicsMask, ExclusionVolume};

/// A failure to configure the mocap-hull dynamics policy.
///
/// Configuration is the only fallible step: once
/// [`HullPolicyParams`] is built, [`MocapHull::plan`] is total — a pose the
/// buffer will not answer becomes reported [`UncoveredWindow`], never an
/// error and never a guess.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum DynamicsError {
    /// A policy parameter is out of contract.
    #[error("invalid dynamics parameter `{what}`: {value}")]
    InvalidParams {
        /// Which parameter.
        what: &'static str,
        /// The offending value, rendered with `Display`.
        value: String,
    },
}

/// `x` narrowed to `f32`, never rounding upward (`≤ x`).
///
/// This parallels [`PlacedHull::aabb`](auga_core::hull::PlacedHull::aabb),
/// but rounds a dilated union of two placements outward instead of one
/// undilated placement.
pub(crate) fn narrow_down(x: f64) -> f32 {
    let v = x as f32;
    if f64::from(v) > x { v.next_down() } else { v }
}

/// `x` narrowed to `f32`, never rounding downward (`≥ x`). See
/// [`narrow_down`].
pub(crate) fn narrow_up(x: f64) -> f32 {
    let v = x as f32;
    if f64::from(v) < x { v.next_up() } else { v }
}

/// The seam projection: the exclusion volumes and the per-mask
/// occupied-weight factor, and nothing else.
///
/// Kept here rather than on [`HullMask`] so the frozen currency
/// ([`DynamicsMask`], [`ExclusionVolume`]) appears in exactly one place.
///
/// `occupied_weight_q16` is at most [`RESP_ONE`](crate::response::RESP_ONE)
/// = 65,536 by construction — [`HullPolicyParams::new`] rejects a larger
/// factor and [`HullMask::empty`] uses `RESP_ONE` — and that bound is the
/// only thing [`DynamicsMask::with_occupied_weight_q16`] checks, so its
/// refusal cannot happen here. The arm for it is total rather than a panic: it returns the volumes at the seam's neutral factor,
/// exactly the projection this function made before the factor existed.
pub(crate) fn project(exclusions: &[HullExclusion], occupied_weight_q16: u32) -> DynamicsMask {
    let volumes = || {
        exclusions
            .iter()
            .map(|e| e.volume)
            .collect::<Vec<ExclusionVolume>>()
    };
    DynamicsMask::new(volumes())
        .with_occupied_weight_q16(occupied_weight_q16)
        .unwrap_or_else(|_| DynamicsMask::new(volumes()))
}

#[cfg(test)]
mod tests {
    use super::{narrow_down, narrow_up};

    #[test]
    fn narrowing_rounds_outward() {
        let x = 0.1_f64;
        assert!(f64::from(narrow_down(x)) <= x);
        assert!(f64::from(narrow_up(x)) >= x);
        assert_eq!(narrow_down(0.5), 0.5_f32);
        assert_eq!(narrow_up(0.5), 0.5_f32);
        // Non-vacuity: the sweep must actually contain values each
        // direction *moves*, or the invariant would hold for a plain
        // `as f32` too and this test would prove nothing.
        let mut moved_down = 0_u32;
        let mut moved_up = 0_u32;
        for i in -1000..1000 {
            let v = f64::from(i) * 0.0173_f64;
            assert!(f64::from(narrow_down(v)) <= v, "narrow_down({v})");
            assert!(f64::from(narrow_up(v)) >= v, "narrow_up({v})");
            if narrow_down(v) != v as f32 {
                moved_down += 1;
            }
            if narrow_up(v) != v as f32 {
                moved_up += 1;
            }
        }
        assert!(moved_down > 0, "narrow_down never stepped: vacuous sweep");
        assert!(moved_up > 0, "narrow_up never stepped: vacuous sweep");
        assert!(narrow_up(1.0e40).is_infinite());
        assert!(narrow_down(-1.0e40).is_infinite());
    }
}
