//! The `MocapHull` dynamics policy: time-indexed exclusion volumes swept
//! from a tracked body's hull and its pose history.
//!
//! # What this module produces, and what it can never produce
//!
//! A tracked hull is a **`DynamicsPolicy` input, not a positive geometry
//! provider**. Everything here therefore has exactly one shape:
//! it *removes* input from static fusion, or it *reports* where an entity
//! was. The three products are
//!
//! 1. [`ExclusionVolume`]s carried by [`HullExclusion`] — one per hull per
//!    covered sub-step, each with its own `[from, until]` interval;
//! 2. an **attenuation currency** — [`HullMask::weight_factor_q16`], the
//!    Q0.16 factor an incoming static observation's weight is multiplied
//!    by, in the same fixed-point arithmetic as [`crate::response`];
//!
//! A further output is a *non*-product and is deliberately visible: the
//! windows this policy could not honestly cover
//! ([`HullMask::uncovered`]).
//!
//! Nothing here returns a height, a signed distance, a
//! [`GeometryObs`](auga_core::GeometryObs), a [`DemCell`](auga_core::DemCell),
//! a [`Voxel`](auga_core::Voxel), a free-space claim or a deposition
//! inference, and the swept path is **not** retained after the entity
//! leaves: outside every emitted `[from, until]` the attenuation factor is
//! exactly [`RESP_ONE`](crate::response::RESP_ONE), the arithmetic
//! identity, so the region falls back to whatever the static map's own
//! evidence says.
//!
//! # A hull is not terrain
//!
//! There is no conversion from anything in this module into geometry
//! evidence — it does not compile. On the channel this workspace builds on
//! (`rust-toolchain.toml` says `channel = "1.98.1"`), `rustdoc` checks only
//! that a `compile_fail` snippet *fails*, never that it failed for the
//! annotated reason; the code check exists but is nightly-gated, so it runs
//! only under nightly or `RUSTC_BOOTSTRAP=1` — and even there it asks only
//! whether the annotated code is *among* the errors emitted. The two snippets below are therefore pinned by this one, which
//! holds under either behaviour: it is the same program **minus the
//! conversion line**, and it compiles and runs.
//! (Same construction as
//! [`PlacedHull`](auga_core::hull::PlacedHull)'s, for the same reason.)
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
//! [`DynCtx`] carries only the instant, and its doc anticipates growing
//! "when the first policy lands". This *is* the first policy, and it did
//! not need the growth: [`DynamicsPolicy::mask`](auga_core::DynamicsPolicy::mask) takes `&mut self`, so the
//! policy borrows its hull set and the [`PoseBuffer`](auga_core::PoseBuffer), and owns only the
//! one instant it was last asked about
//! ([`MocapHull::last_evaluated`]) — no pose, sample or placement, and no
//! per-body state of any kind — and reads only `ctx.stamp` from the
//! context.
//!
//! # Sub-stepping
//!
//! One pose per frame stretched across an interval is wrong by however far
//! the body moved inside that interval. The policy therefore evaluates the
//! window `[from, until]` as a [`SubStepPlan`] of at most
//! [`HullPolicyParams::max_substep`]-long sub-steps, places the hull at
//! **every sub-step boundary** through [`Hull::place_at`](auga_core::hull::Hull::place_at), and emits one exclusion per hull per sub-step
//! whose boundary placements are available and whose bounds are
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
//! That condition is the only one the bound rests on, and this policy
//! cannot decide it. It is the same declaration [`PoseBuffer`](auga_core::PoseBuffer)'s σ
//! guarantee rests on, but the seam checks the declaration only on a
//! bracket a query **interpolates within**, and on the interval an
//! extrapolation is continued from. An **exact-sample hit is answered
//! from the stored sample with no check at all** (`auga_core::seam::pose`,
//! [`PoseBuffer::at`]: the `Ok(idx) => raw_sample(…)` arm; `envelope_holds`
//! is reached from `interpolate` and `extrapolate` only). Sub-step
//! boundaries normally land on sample instants, so when both boundaries of
//! a sub-step are exact hits **nothing has examined the declaration
//! anywhere inside that sub-step**: a bracket lying strictly inside it can
//! falsify the declaration, the two boundary queries still succeed, and the
//! policy emits a volume that is not a bound — with
//! [`HullMask::uncovered`] empty. Sized under "The residual this bound
//! leaves" below; it is measured, not hypothetical.
//!
//! What pins the `h/2` factor. Containment alone does not: on the fast
//! fixture in `tests/dynamics.rs` the endpoint union misses by 0.3919 mm
//! against a 77.70 mm bridge, so a bridge two orders of magnitude too
//! small would still contain that hull. The magnitude is therefore
//! asserted **directly against its closed form**, re-derived in the test
//! from [`PoseBuffer::max_speed`](auga_core::PoseBuffer::max_speed), [`PoseBuffer::max_angular_rate`](auga_core::PoseBuffer::max_angular_rate) and
//! the hull's own largest part reach, and separated there from the two
//! nearest wrong rules (a full-step `h` instead of `h/2`, and a
//! translation-only `v_max` that drops the rotational term).
//!
//! ## The residual this bound leaves, sized
//!
//! **A sub-step spanning a falsified bracket between two answered
//! boundaries emits a volume that is unsound and unreported.** Measured on
//! an ordinary configuration in `tests/dynamics.rs`
//! (`a_falsified_bracket_inside_a_substep_emits_an_unreported_volume`):
//! samples at 0, 10 and 20 ms, a 5 m excursion at the middle one (500 m/s
//! against a declared 5 m/s), one 20 ms sub-step, `DropCoverage`,
//! `SUPPRESS`. Every instant the seam has to interpolate for is refused —
//! 2.5, 5, 7.5, 12.5, 15 and 17.5 ms all give [`PoseError::Gap`](auga_core::PoseError::Gap) — while
//! all three sample instants are answered. The sub-step's two boundaries
//! *are* two of those sample instants, so the policy emits **1 exclusion,
//! 2 renders, 0 uncovered**, and the **policy** hull (margin 0.02 m, hull
//! error 0.05 m, k = 3) placed at the buffer's own answered 10 ms sample
//! lies **3.8793 m** outside the emitted volume (`5.0000 m` of excursion
//! less `1.0430 m` of that hull and `0.0777 m` of bridge).
//!
//! **Those two figures are two different hulls against two different
//! boxes, not one hull measured twice**, and neither answers the
//! like-for-like question *how far outside the emitted volume is the
//! entity itself*: the **declared** hull against the **emitted volume**
//! measures **3.9503 m**. Because the policy hull over-approximates the
//! entity, quoting 3.8793 m as *the* miss understates the physical
//! geometry by **71 mm**. All three are measured in `tests/exclusion.rs`
//! (`the_gate_admits_the_entity_across_a_falsified_bracket`), which
//! rebuilds this fixture and prints the three side by side.
//!
//! Nothing masks the entity where it is: 0 of 1 witnesses attenuated. The
//! same policy on a conformant 2 m/s straight line contains its interior
//! instant with 77.7 mm to spare and masks 1 of 1.
//!
//! **This module does not close that residual and does not claim to.**
//! Closing it needs the seam: a way to ask *"does the declaration hold
//! over `[a, b]`?"*. Two repairs that look sufficient are not, and both
//! are measured in
//! `no_fixed_probe_of_the_pose_seam_sees_the_falsified_bracket`:
//!
//! - **Probing more instants.** For each of four fixed interior-probe sets
//!   (k = 1, 3, 7, 15) there is a pair of buffers with identical sample
//!   instants that answer every probe *and* both boundaries with identical
//!   poses, one of which carries the 5 m excursion between two of them.
//!   The two emitted volumes are bit-identical, so no rule that is a
//!   function of those answers separates them. `PoseBuffer`'s public
//!   surface cannot enumerate samples or brackets, so this policy has no
//!   other move.
//! - **Checking the bracket that encloses an exact-sample hit.** With
//!   samples every 2 ms and the excursion at 10 ms, the brackets enclosing
//!   both boundaries are conformant (1 ms and 19 ms answer, 9 ms and 11 ms
//!   refuse), so both boundaries are still answered and the same 3.8793 m
//!   miss is emitted with `uncovered` empty.
//!
//! # Tracking gaps
//!
//! A [`PoseError::Gap`](auga_core::PoseError::Gap) returns no pose, and this policy never bridges
//! one: every placement goes through [`PoseBuffer::at`](auga_core::PoseBuffer::at), which refuses
//! across a gap, so no exclusion is ever computed from a pose interpolated
//! across a gap.
//!
//! ## The residual, stated plainly
//!
//! This is the second of the **two** residuals this module leaves open.
//! The other belongs to the sub-step bound itself and is above; it differs
//! in the way that matters most to a consumer — that one is **not**
//! reported through [`HullMask::uncovered`], and this one is.
//!
//! During a tracking gap, the mask applies no attenuation. Observations
//! whose geometry requires the missing pose are not fused, but other sensors
//! may still fuse the entity as terrain. Each lost sub-step is reported as an
//! [`UncoveredWindow`] carrying the body, interval and reason.
//!
//! # Attenuation, and its relationship to contradiction decay
//!
//! [`HullMask::weight_factor_q16`] multiplies the **observation** weight
//! `w` of a static update landing inside an active exclusion, exactly as
//! `r(age)` does, through the very same primitive
//! ([`apply_factor_q16`](crate::response::apply_factor_q16)). Contradiction
//! decay multiplies the **stored** weight `W` on a confident sign
//! flip. Different operand, different trigger, no duplication: nothing in
//! this module calls [`decay_weight`](crate::response::decay_weight) or
//! touches a stored weight.
//!
//! At the default [`HullPolicyParams::SUPPRESS`] the factor inside an
//! occupied volume is `0`, and [`fuse_voxel`](crate::cpu::fuse_voxel)
//! documents `w == 0` as a no-op returning `prev` — so the strongest thing
//! this policy can do to the static map is leave it exactly as it was.
//! Outside every `[from, until]` the factor is
//! [`RESP_ONE`](crate::response::RESP_ONE), whose weight application is the
//! exact identity.

mod mask;
mod policy;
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
