//! [`MocapHull`] — the default [`DynamicsPolicy`] implementation for tracked bodies.

use auga_core::hull::{Hull, HullError};
use auga_core::{
    Aabb, Duration, DynCtx, DynamicsMask, DynamicsPolicy, ExclusionVolume, IntervalAssessment,
    PoseBuffer, Timestamp,
};

use crate::response::RESP_ONE;

use super::mask::{HullExclusion, HullMask, HullRender, UncoveredReason, UncoveredWindow};
use super::substep::SubStepPlan;
use super::{DynamicsError, narrow_down, narrow_up};

/// What the policy does for a sub-step whose pose the buffer will not
/// answer.
///
/// [`DropCoverage`](Self::DropCoverage) reports the loss and emits no
/// volume. The CPU masked integrator suppresses observations stamped inside
/// a reported window; the frozen seam and GPU integrator do not. This can
/// over-exclude unrelated evidence because the report has no spatial region.
/// The stance is an explicit argument of [`HullPolicyParams::new`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum GapPolicy {
    /// **Remove coverage.** No volume for that body over that sub-step;
    /// the window is reported in
    /// [`HullMask::uncovered`](super::HullMask::uncovered) with the
    /// refusal's own reason. No pose is reused, interpolated or invented.
    ///
    /// The entity remains physically present. The CPU masked integrator now
    /// suppresses all observations stamped in a reported window; because
    /// windows have no spatial region, this can discard unrelated evidence.
    /// The frozen seam and GPU integrator do not apply this suppression.
    /// Reporting coverage loss alone does not close that residual.
    DropCoverage,
}

/// Validated parameters of [`MocapHull`].
///
/// The caller must choose and provide the under-exclusive gap policy explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HullPolicyParams {
    max_substep: Duration,
    max_substeps: u32,
    gap: GapPolicy,
    occupied_weight_q16: u32,
}

impl HullPolicyParams {
    /// Largest accepted sub-step count: the facade schema's `hull.max_substeps`
    /// maximum. It bounds the per-hull placement collection and the mask work
    /// one plan can request to a finite size while keeping every documented
    /// sizing valid: the `auga` export plans a whole session window in
    /// `max_substep` steps, so a 180 s take at the 10 ms default needs about
    /// 18,000, and the `loopback_motive` example asks for
    /// `seconds · 100 + 1024`.
    pub const MAX_SUBSTEPS: u32 = 1_000_000;

    /// Full suppression of static evidence inside an occupied volume:
    /// weight factor `0`.
    ///
    /// [`fuse_voxel`](crate::cpu::fuse_voxel) documents `w == 0` as a
    /// no-op returning `prev`, so this is the strongest effect the policy
    /// can have: the update does nothing at all.
    pub const SUPPRESS: u32 = 0;

    /// No attenuation: the mask still reports where the entity was, but an
    /// observation landing inside it keeps its full weight
    /// ([`RESP_ONE`](crate::response::RESP_ONE) is the exact identity).
    ///
    /// The mask-only stance, for a consumer that wants to make the
    /// suppression decision itself.
    pub const NO_ATTENUATION: u32 = RESP_ONE;

    /// Parameters from their four components.
    ///
    /// # Errors
    ///
    /// [`DynamicsError::InvalidParams`] if `max_substep` is not strictly
    /// positive, `max_substeps` is outside `1..=MAX_SUBSTEPS`, or
    /// `occupied_weight_q16` exceeds [`RESP_ONE`](crate::response::RESP_ONE)
    /// (attenuation never amplifies).
    pub fn new(
        max_substep: Duration,
        max_substeps: u32,
        gap: GapPolicy,
        occupied_weight_q16: u32,
    ) -> Result<Self, DynamicsError> {
        if max_substep.as_nanos() <= 0 {
            return Err(DynamicsError::InvalidParams {
                what: "max_substep must be > 0",
                value: max_substep.as_nanos().to_string(),
            });
        }
        if max_substeps == 0 {
            return Err(DynamicsError::InvalidParams {
                what: "max_substeps must be >= 1",
                value: "0".to_string(),
            });
        }
        if max_substeps > Self::MAX_SUBSTEPS {
            return Err(DynamicsError::InvalidParams {
                what: "max_substeps must be <= HullPolicyParams::MAX_SUBSTEPS",
                value: max_substeps.to_string(),
            });
        }
        if occupied_weight_q16 > RESP_ONE {
            return Err(DynamicsError::InvalidParams {
                what: "occupied_weight_q16 must be <= RESP_ONE (attenuation never amplifies)",
                value: occupied_weight_q16.to_string(),
            });
        }
        Ok(Self {
            max_substep,
            max_substeps,
            gap,
            occupied_weight_q16,
        })
    }

    /// The longest sub-step the window is cut into.
    #[must_use]
    pub const fn max_substep(&self) -> Duration {
        self.max_substep
    }

    /// The cap on how many sub-steps one evaluation produces — the bound
    /// that keeps a mask's allocation and work proportional to a
    /// configured constant rather than to the caller's window.
    #[must_use]
    pub const fn max_substeps(&self) -> u32 {
        self.max_substeps
    }

    /// What happens when the pose seam refuses.
    #[must_use]
    pub const fn gap(&self) -> GapPolicy {
        self.gap
    }

    /// The Q0.16 weight factor applied inside an occupied volume.
    #[must_use]
    pub const fn occupied_weight_q16(&self) -> u32 {
        self.occupied_weight_q16
    }
}

#[cfg(test)]
mod tests {
    use super::{GapPolicy, HullPolicyParams, SubStepPlan, boundary_bridge, substep_bridge};
    use crate::dynamics::DynamicsError;
    use auga_core::{Duration, Timestamp};

    /// A sub-step spanning the whole timestamp
    /// domain, `i64::MIN ..= i64::MAX`, is `2^64 − 1` =
    /// 18,446,744,073,709,551,615 ns long, beyond `Duration`'s `i64`
    /// range. Its midpoint lies `(2^64 − 1) / 2` ns = 9,223,372,036.8547758075 s
    /// from both boundaries, so a body declared at 1 m/s can be
    /// 9,223,372,036.8547758075 m from either boundary placement there, and
    /// both bridge paths must reach that far. A span clipped to `i64::MAX` ns
    /// bridges only `i64::MAX / 2` ns × 1 m/s = 4,611,686,018.4273879035 m.
    #[test]
    fn full_range_substep_bridge_covers_its_midpoint() {
        // By hand: (2^64 − 1) ns / 2 × 1 m/s, in metres.
        #[allow(
            clippy::excessive_precision,
            reason = "the exact hand-derived value, written out; f64 rounds it"
        )]
        const MIDPOINT_REACH_M: f64 = 9_223_372_036.854_775_807_5;
        // An f64 ulp at this magnitude is 2^-19 m ≈ 1.9 µm.
        const TOL_M: f64 = 1e-5;
        let from = Timestamp::from_nanos(i64::MIN);
        let until = Timestamp::from_nanos(i64::MAX);

        // `MocapHull::plan`'s exclusion volume (`HullExclusion::bridge_m`).
        let bridge = substep_bridge(1.0, from, until);
        assert!(
            (bridge - MIDPOINT_REACH_M).abs() <= TOL_M,
            "exclusion bridge {bridge} m, want {MIDPOINT_REACH_M} m"
        );

        // The render dilation (`HullRender::extra_dilation_m`), over one
        // sub-step covering the whole domain: ⌈(2^64 − 1) / (2^63 − 1)⌉ = 3
        // sub-steps wanted, capped to 1.
        let plan = SubStepPlan::new(from, until, Duration::from_nanos(i64::MAX), 1);
        assert_eq!(plan.count(), 1);
        assert_eq!(plan.substep(0), (from, until));
        for k in 0..=1 {
            let extra = boundary_bridge(&plan, k, 1.0);
            assert!(
                (extra - MIDPOINT_REACH_M).abs() <= TOL_M,
                "render {k} dilation {extra} m, want {MIDPOINT_REACH_M} m"
            );
        }
    }

    /// Every placement refusal maps to its own [`UncoveredReason`](super::UncoveredReason).
    ///
    /// `Hull::place_at` never returns `HullError::Bounds` today, so the plan
    /// path cannot reach that arm; the mapping is pinned here directly.
    #[test]
    fn each_placement_refusal_maps_to_its_own_reason() {
        use super::UncoveredReason;
        use auga_core::hull::HullError;
        use auga_core::map::Aabb;
        use auga_core::{BodyId, PoseError};

        let unrepresentable = Aabb::new([f32::NAN; 3], [0.0; 3]).expect_err("non-finite corner");
        let table = [
            (HullError::Pose(PoseError::Gap), UncoveredReason::PoseGap),
            (
                HullError::Pose(PoseError::Extrapolation),
                UncoveredReason::PoseExtrapolation,
            ),
            (
                HullError::Pose(PoseError::UnknownBody(BodyId::new(3))),
                UncoveredReason::UnknownBody,
            ),
            (
                HullError::Pose(PoseError::EvictedHistory),
                UncoveredReason::EvictedHistory,
            ),
            (HullError::Bounds(unrepresentable), UncoveredReason::Bounds),
            (
                HullError::Pose(PoseError::BodyMismatch),
                UncoveredReason::PoseOther,
            ),
        ];
        for (error, reason) in table {
            assert_eq!(UncoveredReason::of(&error), reason, "{error:?}");
        }
    }

    #[test]
    fn max_substeps_bounds_policy_planning_work() {
        let accepted = HullPolicyParams::new(
            Duration::from_millis(1),
            HullPolicyParams::MAX_SUBSTEPS,
            GapPolicy::DropCoverage,
            HullPolicyParams::SUPPRESS,
        );
        assert!(accepted.is_ok());

        for max_substeps in [HullPolicyParams::MAX_SUBSTEPS + 1, u32::MAX] {
            assert!(matches!(
                HullPolicyParams::new(
                    Duration::from_millis(1),
                    max_substeps,
                    GapPolicy::DropCoverage,
                    HullPolicyParams::SUPPRESS,
                ),
                Err(DynamicsError::InvalidParams {
                    what: "max_substeps must be <= HullPolicyParams::MAX_SUBSTEPS",
                    ..
                })
            ));
        }
    }
}

/// `MocapHull`: the dynamics policy that sweeps configured
/// entity hulls through the pose buffer and reports time-indexed exclusion
/// volumes.
///
/// Borrows its hull set and its [`PoseBuffer`]; owns only the last instant
/// it was asked about. **No pose, sample or placement survives a call**: every placement is a fresh [`PoseBuffer::at`] query at
/// the instant it is labelled with.
///
/// ```
/// use auga_core::hull::{
///     GeometryProvenance, Hull, HullPart, InflationPolicy, Primitive, SphereShape,
/// };
/// use auga_core::{
///     Body, BodyId, Duration, DynCtx, DynamicsPolicy, Pose, PoseBuffer, PoseSource,
///     RigidBodySample, Rotation, Timestamp, World,
/// };
/// use auga_fusion::dynamics::{GapPolicy, HullPolicyParams, MocapHull};
///
/// # fn main() -> Result<(), Box<dyn core::error::Error>> {
/// let body = BodyId::new(1);
/// let hull = Hull::new(
///     body,
///     "ball",
///     vec![HullPart::new(
///         "ball",
///         Primitive::Sphere(SphereShape::new(0.10)?),
///         [0.0; 3],
///         Rotation::identity(),
///         GeometryProvenance::Assumed,
///     )?],
///     InflationPolicy::new(0.0, 0.0, 1.0)?,
/// )?;
///
/// // Two samples 10 ms apart, the body sliding along +x at 1 m/s.
/// let mut poses = PoseBuffer::new();
/// for (i, x) in [(0_i64, 0.0_f64), (1, 0.01)] {
///     poses.ingest(RigidBodySample {
///         body,
///         stamp: Timestamp::from_nanos(i * 10_000_000),
///         pose: Pose::<Body, World>::from_parts(body, (), [x, 0.0, 0.0], Rotation::identity()).expect("finite pose"),
///         mean_marker_error: 0.001,
///     }).expect("valid pose sample");
/// }
///
/// let hulls = [hull];
/// // `GapPolicy::DropCoverage` is the only available arm and it is
/// // *under*-exclusive: across a `PoseError::Gap` this policy masks
/// // nothing at all, while the entity is still physically there. That
/// // CPU integration suppresses observations stamped in reported windows.
/// // It is written out here rather than defaulted.
/// let params = HullPolicyParams::new(
///     Duration::from_millis(2),
///     64,
///     GapPolicy::DropCoverage,
///     HullPolicyParams::SUPPRESS,
/// )?;
/// let mut policy = MocapHull::new(&hulls, &poses, params);
///
/// // 0 → 10 ms in 2 ms sub-steps: five volumes, six placements.
/// let mask = policy.plan(Timestamp::from_nanos(0), Timestamp::from_nanos(10_000_000));
/// assert_eq!(mask.substeps(), 5);
/// assert_eq!(mask.exclusions().len(), 5);
/// assert_eq!(mask.renders().len(), 6);
/// assert!(mask.uncovered().is_empty());
///
/// // Inside an occupied volume a static update is fully suppressed; the
/// // instant after the window it is the exact identity again.
/// let inside = [0.005_f32, 0.0, 0.0];
/// assert_eq!(mask.attenuate(64, inside, Timestamp::from_nanos(5_000_000)), 0);
/// assert_eq!(mask.attenuate(64, inside, Timestamp::from_nanos(20_000_000)), 64);
///
/// // The frozen seam sees the volumes and the per-mask factor, nothing else.
/// let seam = DynamicsPolicy::mask(&mut policy, &DynCtx::new(Timestamp::from_nanos(10_000_000)));
/// assert_eq!(seam.exclusions().len(), 1); // first call: one instant, one sub-step
/// assert_eq!(seam.occupied_weight_q16(), HullPolicyParams::SUPPRESS);
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct MocapHull<'a> {
    hulls: &'a [Hull],
    poses: &'a PoseBuffer,
    params: HullPolicyParams,
    last_evaluated: Option<Timestamp>,
}

impl<'a> MocapHull<'a> {
    /// A policy over `hulls`, resolving poses from `poses`.
    ///
    /// Infallible: `params` is already validated, and a hull the buffer has
    /// never heard of is a reported [`UncoveredWindow`], not a construction
    /// error — the buffer legitimately fills up after the policy is built.
    #[must_use]
    pub fn new(hulls: &'a [Hull], poses: &'a PoseBuffer, params: HullPolicyParams) -> Self {
        Self {
            hulls,
            poses,
            params,
            last_evaluated: None,
        }
    }

    /// The parameters.
    #[must_use]
    pub const fn params(&self) -> &HullPolicyParams {
        &self.params
    }

    /// The last instant [`mask`](DynamicsPolicy::mask) was called with —
    /// the start of the next seam-driven window.
    ///
    /// Advanced by [`mask_detailed`](Self::mask_detailed) and
    /// [`DynamicsPolicy::mask`] only. [`plan`](Self::plan) does **not**
    /// advance it; see that method.
    #[must_use]
    pub const fn last_evaluated(&self) -> Option<Timestamp> {
        self.last_evaluated
    }

    /// Evaluates the window `[from, until]` and returns the full report.
    ///
    /// A reversed window collapses to the single instant `until`
    /// ([`SubStepPlan::new`]); the policy never invents backwards coverage.
    /// Total — every refusal is reported, none is an error and none is a
    /// guess.
    ///
    /// Each sub-step requires `assess_interval` to answer `Assessed`, both
    /// boundary placements to succeed, and representable bounds. Otherwise
    /// it emits no volume and reports an uncovered window. Assessment reasons
    /// take precedence over placement reasons. Future assessment variants
    /// refuse the bound. `Assessed` is sampled consistency, not proof of
    /// continuous motion. Boundary renders remain available independently.
    ///
    /// **This method does not advance
    /// [`last_evaluated`](Self::last_evaluated)** — it evaluates exactly
    /// the window it is given and moves no cursor. Only
    /// [`mask_detailed`](Self::mask_detailed) and
    /// [`DynamicsPolicy::mask`] advance it. A caller that mixes the two
    /// APIs therefore gets a seam-driven window that re-covers time already
    /// planned directly; pick one entry point per policy instance, or drive
    /// `plan` alone.
    pub fn plan(&mut self, from: Timestamp, until: Timestamp) -> HullMask {
        let plan = SubStepPlan::new(
            from,
            until,
            self.params.max_substep,
            self.params.max_substeps,
        );
        let n = plan.count();

        let mut exclusions = Vec::new();
        let mut uncovered = Vec::new();
        let mut renders = Vec::new();

        let hulls = self.hulls;
        let poses = self.poses;

        // The declared envelope is the one assumption the sub-step sweep
        // bound rests on — the same one `PoseBuffer`'s σ rests on.

        let v_max = poses.max_speed();
        let w_max = poses.max_angular_rate();

        for hull in hulls {
            let body = hull.body();
            let max_reach = hull
                .parts()
                .iter()
                .map(auga_core::hull::HullPart::reach)
                .fold(0.0_f64, f64::max);
            // Bound on the speed of any point of this hull, m/s.
            let point_speed = v_max + w_max * max_reach;

            // Keep only the preceding boundary placement, queried at its own
            // instant. Assess each sub-step before querying its new boundaries;
            // render geometry remains available even when the bound is refused.
            let mut previous = None;
            for k in 0..n {
                let (a, b) = plan.substep(k);
                let interval_reason = match poses.assess_interval(body, a, b) {
                    Ok(IntervalAssessment::Assessed) => None,
                    Ok(IntervalAssessment::Gap(reason)) => Some(UncoveredReason::Interval(reason)),
                    // SubStepPlan orders its own boundaries, so ReversedInterval
                    // cannot arise here. It and future errors map to PoseOther.
                    Err(err) => Some(UncoveredReason::of(&HullError::Pose(err))),
                    // A future assessment must refuse the bound and be reported.
                    Ok(_) => Some(UncoveredReason::PoseOther),
                };
                let pa = previous.take().unwrap_or_else(|| hull.place_at(poses, a));
                let pb = hull.place_at(poses, b);
                let pair = (&pa, &pb);
                // Assessment takes precedence when a placement also refuses.
                if let Some(reason) = interval_reason {
                    uncovered.push(UncoveredWindow {
                        body,
                        from: a,
                        until: b,
                        reason,
                    });
                } else if let (Ok(pa), Ok(pb)) = pair {
                    let bridge = substep_bridge(point_speed, a, b);
                    let (min_a, max_a) = pa.bounds_f64();
                    let (min_b, max_b) = pb.bounds_f64();
                    let min = core::array::from_fn(|ax| min_a[ax].min(min_b[ax]) - bridge);
                    let max = core::array::from_fn(|ax| max_a[ax].max(max_b[ax]) + bridge);
                    match aabb_outward(min, max) {
                        Some(volume) => exclusions.push(HullExclusion {
                            body,
                            volume: ExclusionVolume {
                                volume,
                                from: a,
                                until: b,
                            },
                            bridge_m: bridge,
                            max_inflation_m: pa.max_inflation().max(pb.max_inflation()),
                        }),
                        None => uncovered.push(UncoveredWindow {
                            body,
                            from: a,
                            until: b,
                            reason: UncoveredReason::Bounds,
                        }),
                    }
                } else {
                    // Whichever boundary refused: report *its* reason. The
                    // `(Ok, Ok)` case is handled above, so the final arm is
                    // dead — stated as a total fallback, never a panic.
                    let reason = match pair {
                        (Err(e), _) => UncoveredReason::of(e),
                        (_, Err(e)) => UncoveredReason::of(e),
                        (Ok(_), Ok(_)) => UncoveredReason::PoseOther,
                    };
                    match self.params.gap {
                        // Coverage is removed and the window is
                        // *reported*. No last known pose is substituted.
                        // The CPU masked integrator suppresses observations over this window.
                        GapPolicy::DropCoverage => uncovered.push(UncoveredWindow {
                            body,
                            from: a,
                            until: b,
                            reason,
                        }),
                    }
                }
                if let Ok(hull_at) = pa {
                    renders.push(HullRender {
                        body,
                        stamp: a,
                        hull: hull_at,
                        extra_dilation_m: boundary_bridge(&plan, k, point_speed),
                    });
                }
                previous = Some(pb);
            }
            if let Some(Ok(hull_at)) = previous {
                renders.push(HullRender {
                    body,
                    stamp: plan.boundary(n),
                    hull: hull_at,
                    extra_dilation_m: boundary_bridge(&plan, n, point_speed),
                });
            }
        }

        HullMask::new(
            &plan,
            exclusions,
            uncovered,
            renders,
            self.params.occupied_weight_q16,
        )
    }

    /// [`plan`](Self::plan) driven by the seam context: the window runs
    /// from the previous evaluated instant to `ctx.stamp`.
    ///
    /// The first call has no previous instant, so its window is the single
    /// instant `ctx.stamp` — the policy never claims to have covered time
    /// it was not asked about. A call with a stamp *earlier* than the last
    /// one is likewise evaluated as that single instant and does not move
    /// the cursor backwards (the integrator delivers observations in `(stamp, …)` order;
    /// this is defence, not a supported mode).
    pub fn mask_detailed(&mut self, ctx: &DynCtx) -> HullMask {
        let from = match self.last_evaluated {
            Some(prev) if prev <= ctx.stamp => prev,
            _ => ctx.stamp,
        };
        let mask = self.plan(from, ctx.stamp);
        self.last_evaluated = Some(match self.last_evaluated {
            Some(prev) if prev > ctx.stamp => prev,
            _ => ctx.stamp,
        });
        mask
    }
}

impl DynamicsPolicy for MocapHull<'_> {
    fn mask(&mut self, ctx: &DynCtx) -> DynamicsMask {
        self.mask_detailed(ctx).to_dynamics_mask()
    }
}

/// The extra dilation the placement at boundary `k` needs in order to
/// cover the sub-steps adjacent to it: the longest neighbour's bridge.
///
/// The `h/2` in that bridge is the distance from an interior instant to its
/// **nearer** boundary, *at the declared motion envelope*, so this value is
/// only a covering dilation **with every boundary render present and over a
/// sub-step the declaration holds across**: the union over `k` of
/// `render(k)` dilated by `boundary_bridge(k)` contains the hull at every
/// instant of each sub-step whose two boundaries were both placed **and
/// over the whole of which the declared envelope holds**.
///
/// The policy queries `assess_interval` for the whole sub-step before
/// claiming its exclusion bound. A refused interval yields an uncovered
/// window even if both boundaries render; this union claims no coverage
/// there. An empty report means sampled consistency and successful
/// placement, not proof that the continuous motion obeyed the envelope.
///
/// One render dilated by its own value covers only the half sub-step
/// nearest it, not a whole sub-step.
fn boundary_bridge(plan: &SubStepPlan, k: u32, point_speed: f64) -> f64 {
    let n = plan.count();
    let mut longest = 0.0_f64;
    if k > 0 {
        let (a, b) = plan.substep(k - 1);
        longest = longest.max(span_secs(a, b));
    }
    if k < n {
        let (a, b) = plan.substep(k);
        longest = longest.max(span_secs(a, b));
    }
    point_speed * 0.5 * longest
}

/// The bridging dilation of the sub-step `[a, b]`,
/// `point_speed · h/2` ([`HullExclusion::bridge_m`]).
fn substep_bridge(point_speed: f64, a: Timestamp, b: Timestamp) -> f64 {
    point_speed * 0.5 * span_secs(a, b)
}

/// The length of `[a, b]` in seconds, both endpoints widened to `i128`
/// before subtraction.
///
/// Two valid timestamps can be up to `2^64 − 1` ns apart, beyond
/// [`Duration`]'s `i64` range; the saturating `Timestamp - Timestamp` would
/// clip such a span to `i64::MAX` ns and so halve the bridge. For a span that
/// fits in `i64` the result is bit-identical to
/// `Duration::as_secs_f64`: both convert the same exact integer to `f64`
/// and scale it by the same `1e-9`.
fn span_secs(a: Timestamp, b: Timestamp) -> f64 {
    let ns = i128::from(b.as_nanos()) - i128::from(a.as_nanos());
    ns as f64 * 1e-9
}

/// An [`Aabb`] from `f64` bounds, each face rounded **outward** into `f32`.
///
/// `None` when the box is not representable — refused, never clipped.
fn aabb_outward(min: [f64; 3], max: [f64; 3]) -> Option<Aabb> {
    let lo: [f32; 3] = core::array::from_fn(|ax| narrow_down(min[ax]));
    let hi: [f32; 3] = core::array::from_fn(|ax| narrow_up(max[ax]));
    Aabb::new(lo, hi).ok()
}
