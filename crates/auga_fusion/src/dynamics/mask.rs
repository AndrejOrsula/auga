//! Every type here is a *report*. None of them can add anything to the
//! static map: the only arithmetic they offer is
//! [`HullMask::weight_factor_q16`], which returns a Q0.16 factor `≤`
//! [`RESP_ONE`] and therefore never amplifies a weight.

use auga_core::hull::PlacedHull;
use auga_core::{
    Aabb, BodyId, DynamicsMask, ExclusionVolume, PoseError, Timestamp, hull::HullError,
};

use crate::response::{RESP_ONE, apply_factor_q16};

/// One sub-step's exclusion: the frozen [`ExclusionVolume`] currency plus
/// the provenance a consumer needs to read it honestly.
///
/// There is no other kind — a sub-step the
/// buffer refuses produces an [`UncoveredWindow`], never a volume — so this
/// type carries no provenance discriminant to read.
///
/// **A tracked exclusion is not the same as a sound one.** The volume
/// bounds the hull over its `[from, until]` only where the buffer's
/// declared motion envelope holds across that whole interval, and the pose
/// seam does not check the declaration on the exact-sample hits these two
/// boundary queries usually are. See the module docs, "The residual this
/// bound leaves, sized".
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct HullExclusion {
    /// The tracked body whose hull produced it.
    pub body: BodyId,
    /// The time-indexed volume, in the frozen seam currency.
    pub volume: ExclusionVolume,
    /// The sub-step bridging dilation, metres:
    /// `(v_max + ω_max·max_reach)·h/2` for a sub-step of length `h`
    /// (module docs). Zero for a zero-length sub-step.
    pub bridge_m: f64,
    /// The largest per-part σ dilation among the placements this volume
    /// came from ([`PlacedHull::max_inflation`]) — the uncertainty share
    /// of the box, as opposed to the declared hull geometry.
    pub max_inflation_m: f64,
}

/// Why a body has no exclusion volume over some window.
///
/// Every variant is a refusal that was **reported**, never a substituted
/// default: an uncovered window means "this policy does not know where the
/// entity was", which is not the same claim as "the entity was not here".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum UncoveredReason {
    /// [`PoseError::Gap`] — the instant cannot be served from a continuous
    /// stretch of this body's history (two causes, one meaning: a dropout
    /// wider than `max_extrapolation`, or samples whose own motion
    /// falsifies the declared envelope).
    PoseGap,
    /// [`PoseError::Extrapolation`] — beyond `max_extrapolation` of the
    /// nearest sample.
    PoseExtrapolation,
    /// [`PoseError::UnknownBody`] — this buffer has never seen the body.
    UnknownBody,
    /// Any other pose-seam or hull failure (a frame-instance mismatch, a
    /// core error). Kept distinct so the documented refusals stay
    /// individually visible.
    PoseOther,
    /// The volume was not representable as an [`Aabb`] — refused, never
    /// clipped.
    Bounds,
    /// [`PoseError::EvictedHistory`] — the boundary instant precedes the
    /// oldest sample the buffer still retains for a body whose older
    /// history was evicted under the retention bound. Refused, not
    /// extrapolated from what is left, and kept distinct from
    /// [`PoseOther`](Self::PoseOther) so a retention shortfall stays
    /// visible.
    EvictedHistory,
}

impl UncoveredReason {
    /// The reason corresponding to a hull-placement failure.
    pub(crate) fn of(err: &HullError) -> Self {
        match err {
            HullError::Pose(PoseError::Gap) => Self::PoseGap,
            HullError::Pose(PoseError::Extrapolation) => Self::PoseExtrapolation,
            HullError::Pose(PoseError::UnknownBody(_)) => Self::UnknownBody,
            HullError::Pose(PoseError::EvictedHistory) => Self::EvictedHistory,
            HullError::Bounds(_) => Self::Bounds,
            _ => Self::PoseOther,
        }
    }
}

/// A window a body's hull could not be excluded over, and why.
///
/// **An uncovered window is a reported hole, not a safe one.** Nothing in
/// this mask attenuates anything over it, and the entity is still
/// physically present — see [`GapPolicy::DropCoverage`](super::GapPolicy)
/// and the module docs for the residual and who owns it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct UncoveredWindow {
    /// The tracked body.
    pub body: BodyId,
    /// Start of the uncovered sub-step.
    pub from: Timestamp,
    /// End of the uncovered sub-step.
    pub until: Timestamp,
    /// Why.
    pub reason: UncoveredReason,
}

/// The
/// σ the hull was placed with is already inside
/// [`PlacedHull`] (`sigma_t`, `sigma_r`, and each part's
/// `inflation`); what this type adds is the dilation the sub-step *sweep*
/// bound contributes on top, which a placement alone cannot know.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct HullRender {
    /// The tracked body.
    pub body: BodyId,
    /// The instant the hull was placed at — the instant the pose seam was
    /// queried, never a nearby frame time.
    pub stamp: Timestamp,
    /// The placed hull: inflated primitives, world poses, per-part
    /// provenance, and the σ of `stamp`.
    pub hull: PlacedHull,
    /// Extra isotropic dilation beyond the placement's own inflation,
    /// metres: the sub-step bridging bound of the longest adjacent
    /// sub-step. Zero for a boundary placement that is not being stretched.
    ///
    /// It bounds the half sub-step on each side of `stamp` *at the declared
    /// motion envelope*, so it is a covering dilation only **with every
    /// boundary render present and over a sub-step the declaration holds
    /// across** — see [`total_dilation_m`](Self::total_dilation_m) for both
    /// conditions and for what the second one costs when it fails.
    pub extra_dilation_m: f64,
}

impl HullRender {
    /// The total isotropic dilation a consumer must apply to the
    /// **declared** hull to obtain a conservative mask, metres:
    /// `max_inflation + extra_dilation_m`.
    ///
    /// [`PlacedHull::max_inflation`] is a fold over every part, not
    /// `parts()[0]`'s — an image mask must cover the worst part, and the
    /// largest part need not be the first declared.
    ///
    /// **Valid for the union of all boundary renders, not for one alone —
    /// and only over a sub-step the declared motion envelope holds
    /// across.** The sweep term bounds motion over half a sub-step, because
    /// every interior instant is within `h/2` of its *nearer* boundary — at
    /// the declared envelope. So a consumer that renders **every**
    /// [`HullRender`] of a mask and dilates each by its own
    /// `total_dilation_m()` covers the hull at every instant of a sub-step
    /// **whose two boundary renders are both present and over the whole of
    /// which the declared envelope holds**. A consumer that takes one
    /// render and dilates by this value covers only the half sub-step
    /// nearest that render's `stamp`, under the same condition.
    ///
    /// **[`HullMask::uncovered`] being empty does not establish that
    /// condition, and this policy cannot.** A refused boundary produces no
    /// render at all, so the claim above is silent wherever `uncovered`
    /// speaks — but not conversely: the pose seam checks the declaration
    /// only on a bracket a query *interpolates within* (or extrapolates
    /// from), never on an exact-sample hit, and sub-step boundaries
    /// normally land on sample instants. **A sub-step whose two boundaries
    /// are answered exact samples with a falsified bracket between them
    /// therefore yields a render union that is not a cover, and nothing
    /// reports it.** Measured in `tests/dynamics.rs`
    /// (`a_falsified_bracket_inside_a_substep_emits_an_unreported_volume`):
    /// three samples 10 ms apart with a 5 m excursion at the middle one,
    /// one 20 ms sub-step — 2 renders, `uncovered` empty, and the declared
    /// hull at the buffer's own answered middle sample **3.9498 m** outside
    /// that union (`total_dilation_m()` = 0.149201 m on both renders).
    ///
    /// The emitted [`HullExclusion`] misses that same instant too, but by
    /// a figure that depends on **which hull** is asked about — the two
    /// are not one hull measured twice. From the *declared* hull above,
    /// the emitted volume is missed by **3.9503 m**. The figure usually
    /// quoted, **3.8793 m**, is the *policy* hull (margin 0.02 m, hull
    /// error 0.05 m, k = 3) the exclusion is built from; because that hull
    /// over-approximates the entity, quoting it as *the* miss understates
    /// the physical geometry by **71 mm**. The module docs size that
    /// residual and say what closing it would take.
    ///
    /// Measured for the refusal half, in the same file: an unknown body
    /// over `[0, 20] ms` yields **0 renders and 2 uncovered windows** — an
    /// empty union over a non-empty [`HullMask::window`] — and the first
    /// two sub-steps of a dropout, `[40, 60] ms`, yield **1 render, 0
    /// exclusions and 2 uncovered windows**, where that single render is
    /// not a cover of anything but its own instant's neighbourhood. Read
    /// [`HullMask::uncovered`] before treating a union of renders as a
    /// cover of a window — and read the module docs before treating an
    /// empty `uncovered` as a guarantee.
    #[must_use]
    pub fn total_dilation_m(&self) -> f64 {
        self.hull.max_inflation() + self.extra_dilation_m
    }
}

/// The full result of one policy evaluation.
///
/// [`HullMask::to_dynamics_mask`] projects it onto the frozen
/// [`DynamicsMask`] currency; everything else here is the richer report the
/// seam has no room for.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct HullMask {
    from: Timestamp,
    until: Timestamp,
    substeps: u32,
    clamped: bool,
    exclusions: Vec<HullExclusion>,
    uncovered: Vec<UncoveredWindow>,
    renders: Vec<HullRender>,
    occupied_weight_q16: u32,
}

impl HullMask {
    pub(crate) fn new(
        plan: &super::SubStepPlan,
        exclusions: Vec<HullExclusion>,
        uncovered: Vec<UncoveredWindow>,
        renders: Vec<HullRender>,
        occupied_weight_q16: u32,
    ) -> Self {
        Self {
            from: plan.from(),
            until: plan.until(),
            substeps: plan.count(),
            clamped: plan.clamped(),
            exclusions,
            uncovered,
            renders,
            occupied_weight_q16,
        }
    }

    /// The mask of a policy with no configured hulls, over the degenerate
    /// window at the epoch: no exclusions, no uncovered windows, no
    /// renders, and the neutral attenuation factor everywhere.
    ///
    /// The explicit "this deployment excludes nothing" answer — the same
    /// stance [`DynamicsMask::empty`] takes, never an implicit fallback.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            from: Timestamp::from_nanos(0),
            until: Timestamp::from_nanos(0),
            substeps: 0,
            clamped: false,
            exclusions: Vec::new(),
            uncovered: Vec::new(),
            renders: Vec::new(),
            occupied_weight_q16: RESP_ONE,
        }
    }

    /// The window this mask was built for.
    #[must_use]
    pub const fn window(&self) -> (Timestamp, Timestamp) {
        (self.from, self.until)
    }

    /// How many sub-steps the window was cut into.
    #[must_use]
    pub const fn substeps(&self) -> u32 {
        self.substeps
    }

    /// Whether the sub-step count hit its configured cap
    /// ([`SubStepPlan::clamped`](super::SubStepPlan::clamped)).
    #[must_use]
    pub const fn clamped(&self) -> bool {
        self.clamped
    }

    /// The exclusions, in `(hull declaration order, sub-step order)`.
    #[must_use]
    pub fn exclusions(&self) -> &[HullExclusion] {
        &self.exclusions
    }

    /// The windows no exclusion could honestly be built for — the
    /// **reported** coverage loss, in `(hull declaration order, sub-step
    /// order)`. Over these windows this mask attenuates nothing anywhere.
    ///
    /// **Not every loss is reported here, and an empty result is not a
    /// guarantee.** Every window a boundary *placement* failed over is;
    /// what is not is a sub-step whose two boundaries the seam answered
    /// while the declared motion envelope is falsified strictly between
    /// them — the volume emitted there is not a bound on the hull, and this
    /// list stays empty. The module docs size that residual — on an
    /// ordinary configuration, **3.8793 m** for the *policy* hull the
    /// volume is built from and **3.9503 m** for the *declared* hull, two
    /// hulls and not one measured twice — and say what closing it would
    /// take.
    #[must_use]
    pub fn uncovered(&self) -> &[UncoveredWindow] {
        &self.uncovered
    }

    /// The render geometry, one entry per successfully placed instant.
    #[must_use]
    pub fn renders(&self) -> &[HullRender] {
        &self.renders
    }

    /// The Q0.16 factor applied to an occupied region's incoming weight.
    #[must_use]
    pub const fn occupied_weight_q16(&self) -> u32 {
        self.occupied_weight_q16
    }

    /// The frozen-seam projection: the exclusion volumes and this mask's
    /// [`occupied_weight_q16`](Self::occupied_weight_q16), which
    /// [`DynamicsMask::occupied_weight_q16`] carries unchanged.
    ///
    /// The seam has no room for [`uncovered`](Self::uncovered) or
    /// [`renders`](Self::renders); a consumer that needs the reported
    /// coverage loss reads this mask, not the projection.
    #[must_use]
    pub fn to_dynamics_mask(&self) -> DynamicsMask {
        super::project(&self.exclusions, self.occupied_weight_q16)
    }

    /// Whether some exclusion of this mask is active at `t` and contains
    /// the world point `p` (metres).
    ///
    /// "Active" is the closed interval `[from, until]` of the exclusion
    /// itself, so a query outside every emitted interval is unaffected by
    /// this mask however close it is in space.
    #[must_use]
    pub fn occupied(&self, p: [f32; 3], t: Timestamp) -> bool {
        self.exclusions
            .iter()
            .any(|e| t >= e.volume.from && t <= e.volume.until && e.volume.volume.contains(p))
    }

    /// The Q0.16 factor an incoming static observation at world point `p`
    /// and instant `t` must have its weight multiplied by.
    ///
    /// [`RESP_ONE`] — the exact arithmetic identity — unless the point is
    /// inside an exclusion that is active at `t`, in which case it is the
    /// configured [`occupied_weight_q16`](Self::occupied_weight_q16)
    /// (`0` by default: fully suppressed).
    ///
    /// **After the entity leaves, nothing is left behind.** The swept path
    /// is not marked free, not marked occupied, not marked anything: for
    /// every `t` outside every emitted `[from, until]` this returns
    /// exactly `RESP_ONE`, so the region falls back to whatever the static
    /// map's own evidence says.
    ///
    /// ```
    /// use auga_core::Timestamp;
    /// use auga_fusion::dynamics::HullMask;
    /// use auga_fusion::response::RESP_ONE;
    ///
    /// let mask = HullMask::empty();
    /// assert_eq!(mask.weight_factor_q16([0.0; 3], Timestamp::from_nanos(0)), RESP_ONE);
    /// assert_eq!(mask.attenuate(37, [0.0; 3], Timestamp::from_nanos(0)), 37);
    /// ```
    #[must_use]
    pub fn weight_factor_q16(&self, p: [f32; 3], t: Timestamp) -> u32 {
        if self.occupied(p, t) {
            self.occupied_weight_q16
        } else {
            RESP_ONE
        }
    }

    /// [`weight_factor_q16`](Self::weight_factor_q16) applied to a weight,
    /// through the same [`apply_factor_q16`] primitive
    /// `r(age)` and contradiction decay use.
    ///
    /// Never amplifies: the factor is `≤ RESP_ONE` by construction
    /// ([`HullPolicyParams::new`](super::HullPolicyParams::new) rejects a
    /// larger one).
    #[must_use]
    pub fn attenuate(&self, w: u16, p: [f32; 3], t: Timestamp) -> u16 {
        apply_factor_q16(w, self.weight_factor_q16(p, t))
    }

    /// The union of every exclusion volume, or `None` when there are none.
    ///
    /// A convenience for a caller sizing an allocation pass; it is not a
    /// claim about any instant — the volumes are time-indexed and this box
    /// is not.
    #[must_use]
    pub fn bounding_volume(&self) -> Option<Aabb> {
        let mut it = self.exclusions.iter();
        let first = it.next()?.volume.volume;
        let mut min = first.min();
        let mut max = first.max();
        for e in it {
            let (lo, hi) = (e.volume.volume.min(), e.volume.volume.max());
            for axis in 0..3 {
                min[axis] = min[axis].min(lo[axis]);
                max[axis] = max[axis].max(hi[axis]);
            }
        }
        Aabb::new(min, max).ok()
    }
}
