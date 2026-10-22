//! For offset `τ`, compare source pose at `t_k` with [`PoseBuffer`] at
//! `t_k − τ`:
//!
//! ```text
//! χ²(τ) = Σ_k [(|Δp_k| / σ_t,k)² + (Ω_k / σ_r,k)²]
//! σ_t,k² = σ²_t,ref,k + σ²_t,src,k
//! σ_r,k² = σ²_r,ref,k + σ²_r,src,k
//! τ* = argmin_τ χ²(τ)
//! σ_τ = √(2 / χ²″(τ*)) (Δχ² = 1)
//! ```
//!
//! `Δp`,`σ_t`: m; geodesic `Ω`,`σ_r`: rad; `τ`,`σ_τ`: s. Rejects flat/stationary
//! χ², σ above [`DEFAULT_MAX_SIGMA_SECS`], or bracket-edge minima (true minimum
//! may lie outside); reports no offset and inflated σ.

use super::ClockError;
use auga_core::{
    Body, BodyId, Duration, FrameInstance, Pose, PoseBuffer, PositiveFinite, Rotation, Timestamp,
    World,
};

/// Default half-width of the offset search bracket, seconds.
///
/// A 100 ms half-width accommodates tens-of-milliseconds encode and
/// network delay with room for the search.
pub const DEFAULT_SEARCH_BOUND_SECS: f64 = 0.100;

/// Default number of coarse-grid intervals across the bracket. 200 intervals
/// over ±100 ms is a 1 ms grid — fine enough that the χ² minimum of a body
/// moving at 0.3 m/s is resolved (1 ms ⇒ 0.3 mm of displacement, well above
/// the reference σ), coarse enough to stay cheap.
pub const DEFAULT_COARSE_STEPS: usize = 200;

/// Default golden-section refinement iterations. 32 shrinks the 2 ms
/// post-grid bracket by `0.618³²` ≈ `2·10⁻⁷`, i.e. below the nanosecond
/// resolution of [`Timestamp`] — the refinement is limited by the timeline,
/// not by the iteration count.
pub const DEFAULT_REFINE_ITERATIONS: usize = 32;

/// Default minimum number of usable observations. Below this the curvature
/// of χ² is being read off too little data to mean anything.
pub const DEFAULT_MIN_OBSERVATIONS: usize = 8;

/// Default largest σ an alignment may report and still count as converged,
/// seconds. Estimates above the 5 ms uncertainty limit are refused.
pub const DEFAULT_MAX_SIGMA_SECS: f64 = 5e-3;

/// Default largest reduced χ² an alignment may have at its minimum and still
/// count as converged.
///
/// **This gate is what stops a sharp but wrong minimum from being reported.**
/// A search over a bounded bracket always *has* an argmin; that the argmin is
/// sharp says only that the residual varies quickly there, not that the two
/// streams agree. The goodness of fit is the separate question, and it is the
/// one that matters: with every residual divided by the quadrature sum of the
/// reference's σ and the observing source's own declared σ, a reduced χ² above
/// 1 means the poses disagree by more than *both parties said they could be
/// wrong by* — at the best offset available. That is a refusal, not a
/// tolerance to widen. (Observed: a true 300 ms latency searched over a
/// ±100 ms bracket produces a crisp minimum at 95.9 ms with a reduced χ² of
/// 2.6·10⁶.)
pub const DEFAULT_MAX_REDUCED_CHI_SQUARED: f64 = 1.0;

/// Largest supported number of coarse-grid intervals. This bounds the
/// per-observation grid scan while allowing substantially finer searches
/// than the default.
pub const MAX_COARSE_STEPS: usize = 1_000_000;

/// One pose observation from the source being timed.
#[derive(Debug, Clone, Copy)]
pub struct FiducialObservation {
    /// The instant this source stamped the observation — for a tier-3 source
    /// that is its arrival time, offset from the truth by the unknown latency
    /// this estimator recovers.
    pub stamp: Timestamp,
    /// The body's pose as this source saw it.
    pub pose: Pose<Body, World>,
    /// This source's own translational 1-σ for that pose, metres. It is
    /// combined in quadrature with the reference's, so the objective is a
    /// properly scaled χ² and its
    /// [goodness of fit](FiducialEstimate::reduced_chi_squared) means
    /// something. Stating it is the caller's job: an estimator cannot invent
    /// how well a source sees.
    pub sigma_t: PositiveFinite<f64>,
    /// This source's own rotational 1-σ for that pose, radians. See
    /// [`sigma_t`](Self::sigma_t).
    pub sigma_r: PositiveFinite<f64>,
}

/// A converged continuous-fiducial-alignment estimate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FiducialEstimate {
    /// The recovered offset, seconds: the source's stamps run this much
    /// *later* than the reference timeline, so subtracting it puts them back.
    pub offset_secs: f64,
    /// 1-σ of that offset, seconds, from the χ² curvature (`Δχ² = 1`).
    pub sigma_secs: f64,
    /// Observations that contributed (answerable at every candidate offset).
    pub observations: usize,
    /// `χ²(τ*)` divided by the number of residuals (`2 ·` observations) — a
    /// reduced χ². Much below 1 means the reference σ are conservative, which
    /// they are by construction; much above 1 means the two streams do not
    /// describe the same motion and the offset should not be trusted however
    /// sharp its minimum.
    pub reduced_chi_squared: f64,
    /// `χ²″(τ*)`, per second squared — the sharpness σ was derived from.
    pub curvature: f64,
}

/// Why an alignment did not converge. Every variant means **no offset**, and
/// reaches the clock report as an inflated σ.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum AlignmentFailure {
    /// Fewer observations were supplied than the aligner requires.
    TooFewObservations {
        /// Observations supplied.
        have: usize,
        /// Observations required.
        need: usize,
    },
    /// An observation belongs to a different tracked body than the one the
    /// caller asked to align.
    BodyMismatch {
        /// Body requested by the caller.
        expected: BodyId,
        /// Runtime identity on the observation's pose.
        found: FrameInstance,
    },
    /// Too few observations are answerable by the reference buffer at *every*
    /// candidate offset. χ² values computed over different subsets are not
    /// comparable, so the support set is fixed up front — and if it is too
    /// small there is nothing to minimise.
    NoCommonSupport {
        /// Observations answerable across the whole bracket.
        have: usize,
        /// Observations required.
        need: usize,
    },
    /// The coarse minimum sits on an edge of the search bracket, so the true
    /// optimum may lie outside it. Widening the bracket is the caller's
    /// decision, not this estimator's guess.
    MinimumAtBracketEdge,
    /// The support set could not reserve bounded storage.
    AllocationFailed,
    /// An externally supplied estimate had an invalid offset or uncertainty.
    InvalidEstimate,
    /// χ² has no positive curvature at the minimum — the classic case being a
    /// body that was not moving, where every offset explains the data equally
    /// well.
    ObjectiveFlat,
    /// The minimum is real but too shallow: the resulting σ exceeds the
    /// aligner's limit, so the estimate would not be usable even if reported.
    SigmaAboveLimit {
        /// The σ that was computed, seconds.
        sigma_secs: f64,
        /// The limit it exceeded, seconds.
        limit_secs: f64,
    },
    /// The minimum is sharp but the poses do not agree there: the reduced χ²
    /// exceeds the limit, so the residual is larger than the reference and
    /// the observing source *together* claimed to be uncertain by. Typically
    /// the true offset lies outside the search bracket, or the two streams
    /// are not watching the same body.
    ResidualsInconsistent {
        /// The reduced χ² at the best offset found.
        reduced_chi_squared: f64,
        /// The limit it exceeded.
        limit: f64,
    },
    /// An observation in the fixed support set became unanswerable during
    /// refinement — the reference buffer changed its mind about an instant
    /// inside the bracket. Reported rather than silently dropped, because
    /// dropping it would change the objective mid-search.
    UnstableSupport,
}

/// The continuous fiducial aligner.
///
/// Deterministic by construction: a fixed grid, a fixed golden-section
/// schedule, a fixed support set, no RNG and no clock. Same observations and
/// same reference buffer ⇒ same estimate, bit for bit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FiducialAligner {
    search_bound_secs: f64,
    coarse_steps: usize,
    refine_iterations: usize,
    min_observations: usize,
    max_sigma_secs: f64,
    max_reduced_chi_squared: f64,
}

impl Default for FiducialAligner {
    fn default() -> Self {
        Self::new()
    }
}

fn reserve_support(count: usize) -> Result<Vec<usize>, AlignmentFailure> {
    let mut support = Vec::new();
    support
        .try_reserve_exact(count)
        .map_err(|_| AlignmentFailure::AllocationFailed)?;
    Ok(support)
}

impl FiducialAligner {
    /// An aligner with the documented defaults.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            search_bound_secs: DEFAULT_SEARCH_BOUND_SECS,
            coarse_steps: DEFAULT_COARSE_STEPS,
            refine_iterations: DEFAULT_REFINE_ITERATIONS,
            min_observations: DEFAULT_MIN_OBSERVATIONS,
            max_sigma_secs: DEFAULT_MAX_SIGMA_SECS,
            max_reduced_chi_squared: DEFAULT_MAX_REDUCED_CHI_SQUARED,
        }
    }

    /// The same aligner searching `±bound_secs` on a grid of `steps`
    /// intervals. Non-finite or non-positive bounds, and fewer than two
    /// steps, are ignored, leaving the current values. A bound that rounds to
    /// zero nanoseconds, cannot be represented on the signed nanosecond
    /// timeline, yields indistinguishable adjacent grid points, or makes the
    /// curvature probe smaller than one nanosecond returns
    /// [`ClockError::MappingOutOfRange`].
    ///
    /// # Errors
    ///
    /// [`ClockError::MappingOutOfRange`] if the bracket or one of its grid
    /// points cannot be represented distinctly on the nanosecond timeline,
    /// or if its curvature probe is below that timeline's resolution.
    /// [`ClockError::SearchStepsOutOfRange`] if `steps` exceeds
    /// [`MAX_COARSE_STEPS`].
    pub fn with_bracket(mut self, bound_secs: f64, steps: usize) -> Result<Self, ClockError> {
        if bound_secs.is_finite() && bound_secs > 0.0 && steps >= 2 {
            if steps > MAX_COARSE_STEPS {
                return Err(ClockError::SearchStepsOutOfRange {
                    steps,
                    max: MAX_COARSE_STEPS,
                });
            }
            if seconds_to_nanos(bound_secs).is_none_or(|nanos| nanos == 0) {
                return Err(ClockError::MappingOutOfRange("fiducial search bracket"));
            }
            let step = 2.0 * bound_secs / steps as f64;
            if seconds_to_nanos(step / 8.0).is_none_or(|nanos| nanos == 0) {
                return Err(ClockError::MappingOutOfRange("fiducial curvature probe"));
            }
            let mut previous = None;
            for j in 0..=steps {
                let tau = j as f64 * step - bound_secs;
                let nanos = seconds_to_nanos(tau)
                    .ok_or(ClockError::MappingOutOfRange("fiducial search grid"))?;
                if previous.is_some_and(|previous| nanos <= previous) {
                    return Err(ClockError::MappingOutOfRange("fiducial search grid"));
                }
                previous = Some(nanos);
            }
            self.search_bound_secs = bound_secs;
            self.coarse_steps = steps;
        }
        Ok(self)
    }

    /// The same aligner with a different convergence limit on σ, seconds.
    #[must_use]
    pub const fn with_max_sigma_secs(mut self, max_sigma_secs: f64) -> Self {
        if max_sigma_secs.is_finite() && max_sigma_secs > 0.0 {
            self.max_sigma_secs = max_sigma_secs;
        }
        self
    }

    /// The same aligner requiring a different minimum number of usable
    /// observations.
    #[must_use]
    pub const fn with_min_observations(mut self, min_observations: usize) -> Self {
        if min_observations >= 2 {
            self.min_observations = min_observations;
        }
        self
    }

    /// The same aligner with a different goodness-of-fit gate.
    #[must_use]
    pub const fn with_max_reduced_chi_squared(mut self, limit: f64) -> Self {
        if limit.is_finite() && limit > 0.0 {
            self.max_reduced_chi_squared = limit;
        }
        self
    }

    /// The goodness-of-fit gate.
    #[must_use]
    pub const fn max_reduced_chi_squared(&self) -> f64 {
        self.max_reduced_chi_squared
    }

    /// The search bracket half-width, seconds.
    #[must_use]
    pub const fn search_bound_secs(&self) -> f64 {
        self.search_bound_secs
    }

    /// The convergence limit on σ, seconds.
    #[must_use]
    pub const fn max_sigma_secs(&self) -> f64 {
        self.max_sigma_secs
    }

    /// Aligns `observations` of `body` against the `reference` pose buffer.
    ///
    /// The caller is expected to have **declared a motion envelope** on
    /// `reference` ([`PoseBuffer::with_motion_envelope`]): the σ it reports
    /// are the weights of this objective, so an under-declared envelope makes
    /// the alignment over-confident in exactly the same way it makes the pose
    /// query over-confident.
    ///
    /// This estimator makes no assumption about *how* the reference buffer
    /// answers an instant — interpolated, extrapolated or refused. It fixes
    /// the support set to the observations the buffer answers at every
    /// candidate offset and refuses if the buffer later changes its mind
    /// ([`AlignmentFailure::UnstableSupport`]).
    ///
    /// # Errors
    ///
    /// [`AlignmentFailure`] whenever the alignment did not converge — which
    /// is an outcome, not a fault: it means this source keeps an inflated σ
    /// and no offset.
    pub fn align(
        &self,
        observations: &[FiducialObservation],
        reference: &PoseBuffer,
        body: BodyId,
    ) -> Result<FiducialEstimate, AlignmentFailure> {
        for observation in observations {
            let found = observation.pose.from_instance();
            if found != FrameInstance::Body(body) {
                return Err(AlignmentFailure::BodyMismatch {
                    expected: body,
                    found,
                });
            }
        }
        if observations.len() < self.min_observations {
            return Err(AlignmentFailure::TooFewObservations {
                have: observations.len(),
                need: self.min_observations,
            });
        }

        let steps = self.coarse_steps.max(2);
        let step = 2.0 * self.search_bound_secs / (steps as f64);
        // Plain arithmetic, not `mul_add`: an FMA and its soft-float
        // fallback round differently, and determinism requires one answer everywhere.
        let tau_at = |j: usize| -> f64 { (j as f64) * step - self.search_bound_secs };

        // Fix the support set: only observations the reference answers at
        // *every* grid offset. χ² over a varying subset is not a function of
        // τ at all, and minimising one would be a bug the search could not
        // see.
        let mut support = reserve_support(observations.len())?;
        for (k, o) in observations.iter().enumerate() {
            let answerable = (0..=steps).all(|j| {
                shift(o.stamp, tau_at(j)).is_some_and(|stamp| reference.at(body, stamp).is_ok())
            });
            if answerable {
                support.push(k);
            }
        }
        if support.len() < self.min_observations {
            return Err(AlignmentFailure::NoCommonSupport {
                have: support.len(),
                need: self.min_observations,
            });
        }

        let objective =
            |tau: f64| -> Option<f64> { chi_squared(observations, &support, reference, body, tau) };

        // Coarse scan.
        let mut best = (
            0_usize,
            objective(tau_at(0)).ok_or(AlignmentFailure::UnstableSupport)?,
        );
        for j in 1..=steps {
            let v = objective(tau_at(j)).ok_or(AlignmentFailure::UnstableSupport)?;
            if v < best.1 {
                best = (j, v);
            }
        }
        if best.0 == 0 || best.0 == steps {
            return Err(AlignmentFailure::MinimumAtBracketEdge);
        }

        // Golden-section refinement inside the straddling bracket.
        let tau = self.refine(tau_at(best.0 - 1), tau_at(best.0 + 1), &objective)?;
        let chi2 = objective(tau).ok_or(AlignmentFailure::UnstableSupport)?;

        // Curvature by a central second difference, on a step far above the
        // timeline's nanosecond resolution so the difference is of the
        // objective and not of the rounding.
        let h = step / 8.0;
        let lo = objective(tau - h).ok_or(AlignmentFailure::UnstableSupport)?;
        let hi = objective(tau + h).ok_or(AlignmentFailure::UnstableSupport)?;
        let curvature = (lo - 2.0 * chi2 + hi) / (h * h);
        if !curvature.is_finite() || curvature <= 0.0 {
            return Err(AlignmentFailure::ObjectiveFlat);
        }

        let sigma_secs = (2.0 / curvature).sqrt();
        if !sigma_secs.is_finite() {
            return Err(AlignmentFailure::ObjectiveFlat);
        }
        if sigma_secs > self.max_sigma_secs {
            return Err(AlignmentFailure::SigmaAboveLimit {
                sigma_secs,
                limit_secs: self.max_sigma_secs,
            });
        }

        let residuals = 2.0 * (support.len() as f64);
        let reduced_chi_squared = chi2 / residuals;
        // `chi2` is finite (checked by `chi_squared`) and `residuals > 0`,
        // so this comparison cannot be NaN-ambiguous.
        if reduced_chi_squared > self.max_reduced_chi_squared {
            return Err(AlignmentFailure::ResidualsInconsistent {
                reduced_chi_squared,
                limit: self.max_reduced_chi_squared,
            });
        }
        Ok(FiducialEstimate {
            offset_secs: tau,
            sigma_secs,
            observations: support.len(),
            reduced_chi_squared,
            curvature,
        })
    }

    /// Golden-section minimisation of `f` on `[lo, hi]`, stopping when the
    /// probes round to the same nanosecond or the iteration budget ends.
    /// If the remaining bracket's rounded endpoints span at most six
    /// nanosecond cells, evaluates every cell at its integer-nanosecond
    /// representative and returns the lowest objective, ties to the earliest.
    /// Otherwise returns the bracket midpoint. No tolerance; deterministic
    /// from the bracket, objective and iteration budget. Any failed objective
    /// evaluation returns `AlignmentFailure::UnstableSupport`.
    fn refine(
        &self,
        lo: f64,
        hi: f64,
        f: &impl Fn(f64) -> Option<f64>,
    ) -> Result<f64, AlignmentFailure> {
        // 1/φ, the golden-section ratio.
        const INV_PHI: f64 = 0.618_033_988_749_894_9;
        let (mut a, mut b) = (lo, hi);
        let mut c = b - INV_PHI * (b - a);
        let mut d = a + INV_PHI * (b - a);
        let mut fc = f(c).ok_or(AlignmentFailure::UnstableSupport)?;
        let mut fd = f(d).ok_or(AlignmentFailure::UnstableSupport)?;
        for _ in 0..self.refine_iterations {
            if let Some(cell) = seconds_to_nanos(c)
                && seconds_to_nanos(d) == Some(cell)
            {
                break;
            }
            if fc < fd {
                b = d;
                d = c;
                fd = fc;
                c = b - INV_PHI * (b - a);
                fc = f(c).ok_or(AlignmentFailure::UnstableSupport)?;
            } else {
                a = c;
                c = d;
                fc = fd;
                d = a + INV_PHI * (b - a);
                fd = f(d).ok_or(AlignmentFailure::UnstableSupport)?;
            }
        }
        if let (Some(first), Some(last)) = (seconds_to_nanos(a), seconds_to_nanos(b))
            && last
                .checked_sub(first)
                .is_some_and(|span| (0..6).contains(&span))
        {
            // Include both endpoint cells: the minimising cell can intersect
            // the bracket even when its integer representative is outside it.
            let mut best = None;
            for nanos in first..=last {
                let tau = nanos as f64 / 1e9;
                let value = f(tau).ok_or(AlignmentFailure::UnstableSupport)?;
                if best.is_none_or(|(_, minimum)| value < minimum) {
                    best = Some((tau, value));
                }
            }
            if let Some((tau, _)) = best {
                return Ok(tau);
            }
        }
        Ok(0.5 * (a + b))
    }
}

/// `χ²(τ)` over the fixed support set, or `None` if any supported
/// observation is unanswerable at this offset.
fn chi_squared(
    observations: &[FiducialObservation],
    support: &[usize],
    reference: &PoseBuffer,
    body: BodyId,
    tau: f64,
) -> Option<f64> {
    let mut acc = 0.0_f64;
    for &k in support {
        let o = observations.get(k)?;
        let answer = reference.at(body, shift(o.stamp, tau)?).ok()?;
        let dp = distance(o.pose.translation(), answer.pose.translation());
        let dr = geodesic_angle(&o.pose.rotation(), &answer.pose.rotation())?;
        // Quadrature sum of the reference's uncertainty at this instant and
        // the observing source's own: both parties' stated uncertainty, and
        // nothing invented.
        let sigma_t = quadrature(answer.sigma_t.get(), o.sigma_t.get());
        let sigma_r = quadrature(answer.sigma_r.get(), o.sigma_r.get());
        let st = dp / sigma_t;
        let sr = dr / sigma_r;
        acc += st * st + sr * sr;
    }
    acc.is_finite().then_some(acc)
}

/// The geodesic angle between two rotations, radians in `[0, π]`.
///
/// Computed as **`2·atan2(|v|, |w|)`** on the normalised relative quaternion
/// `q = a* ⊗ b`, never as the algebraically equivalent `2·acos|⟨q_a, q_b⟩|`.
///
/// The two forms are not numerically equivalent anywhere near zero. `acos` has
/// infinite derivative at `1`, so a dot product that is `1 − ε` — which is
/// what a unit quaternion produced by a chain of floating-point operations
/// actually looks like — is amplified into a spurious angle of order `√ε`:
/// a representation error of `7·10⁻¹²` becomes an apparent rotation of
/// `7.7·10⁻⁶ rad`. `atan2` has bounded derivative there and returns the `|v|`
/// it was handed, so the same input gives `0`. It is additionally invariant
/// to a common scaling of `|v|` and `w`, which is precisely why the residual
/// norm error cannot reach the result at all; the explicit normalisation
/// below is kept so the two components are read off one consistent
/// quaternion, not for the angle's sake.
///
/// This matters here more than anywhere: the alignment objective is a sum of
/// squared *small* rotational residuals near its minimum, exactly the regime
/// where the `acos` form manufactures a noise floor.
///
/// Returns `None` for a degenerate (zero-norm or non-finite) relative
/// quaternion. That cannot arise from two genuine [`Rotation`]s — the type
/// normalises on construction — but it is reported rather than defaulted to
/// zero, which would be a claim of perfect agreement.
#[must_use]
pub fn geodesic_angle(a: &Rotation, b: &Rotation) -> Option<f64> {
    let [aw, ax, ay, az] = a.quaternion();
    let [bw, bx, by, bz] = b.quaternion();
    // q = conj(a) ⊗ b, in (w, x, y, z) order.
    let qw = aw * bw + ax * bx + ay * by + az * bz;
    let qx = aw * bx - ax * bw - ay * bz + az * by;
    let qy = aw * by + ax * bz - ay * bw - az * bx;
    let qz = aw * bz - ax * by + ay * bx - az * bw;

    let norm = (qw * qw + qx * qx + qy * qy + qz * qz).sqrt();
    if !norm.is_finite() || norm <= 0.0 {
        return None;
    }
    let vector = (qx * qx + qy * qy + qz * qz).sqrt() / norm;
    let scalar = (qw / norm).abs(); // |w| folds the double cover onto [0, π]
    Some(2.0 * vector.atan2(scalar))
}

/// `√(a² + b²)`.
fn quadrature(a: f64, b: f64) -> f64 {
    (a * a + b * b).sqrt()
}

/// Euclidean distance between two points, metres.
fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    let (dx, dy, dz) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Convert seconds to rounded nanoseconds when the signed timeline can hold it.
fn seconds_to_nanos(seconds: f64) -> Option<i64> {
    if !seconds.is_finite() {
        return None;
    }
    let nanos = (seconds * 1e9).round();
    // `i64::MAX as f64` rounds up to 2^63, so the upper bound is exclusive.
    if !nanos.is_finite() || nanos < i64::MIN as f64 || nanos >= -(i64::MIN as f64) {
        return None;
    }
    #[allow(clippy::cast_possible_truncation)]
    Some(nanos as i64)
}

/// `t − τ` on the nanosecond timeline, or `None` if the offset or result is
/// unrepresentable.
fn shift(t: Timestamp, tau_secs: f64) -> Option<Timestamp> {
    let ns = seconds_to_nanos(tau_secs)?;
    t.checked_sub(Duration::from_nanos(ns))
}

#[cfg(test)]
mod tests {
    use super::*;
    use auga_core::{PoseSource as _, PositiveFinite, RigidBodySample};

    /// An observation from a source whose own pose error is at the seam's σ
    /// floor (the synthetic observer is exact in `f64`), so the objective is
    /// dominated by the reference's uncertainty.
    fn observation(stamp: Timestamp, pose: Pose<Body, World>) -> FiducialObservation {
        FiducialObservation {
            stamp,
            pose,
            sigma_t: PositiveFinite::new(1e-6).expect("positive"),
            sigma_r: PositiveFinite::new(1e-6).expect("positive"),
        }
    }

    fn about_z(angle: f64) -> Rotation {
        Rotation::from_axis_angle([0.0, 0.0, 1.0], angle).expect("valid axis")
    }

    /// A naive `acos` geodesic metric used to compare with the robust metric
    /// tested below.
    fn naive_geodesic(a: &Rotation, b: &Rotation) -> f64 {
        let qa = a.quaternion();
        let qb = b.quaternion();
        let dot: f64 = (0..4).map(|k| qa[k] * qb[k]).sum();
        2.0 * dot.abs().min(1.0).acos()
    }

    #[test]
    fn refinement_finds_each_nanosecond_minimum_despite_linear_tilt() {
        let aligner = FiducialAligner::new();
        let step = 2.0 * DEFAULT_SEARCH_BOUND_SECS / DEFAULT_COARSE_STEPS as f64;
        let tau_at = |j: usize| j as f64 * step - DEFAULT_SEARCH_BOUND_SECS;
        let mut misses = Vec::new();
        let mut non_lattice = Vec::new();
        for truth in 29_999_980..=30_000_020_i64 {
            for tilt in [-1e-9, 1e-9] {
                let objective = |tau| {
                    let error = (seconds_to_nanos(tau)? - truth) as f64;
                    Some(error * error + tilt * error)
                };
                let tau = aligner
                    .refine(tau_at(129), tau_at(131), &objective)
                    .unwrap();
                if seconds_to_nanos(tau) != Some(truth) {
                    misses.push((truth, tilt, seconds_to_nanos(tau)));
                }
                if tau.to_bits() != (truth as f64 / 1e9).to_bits() {
                    non_lattice.push((truth, tilt, tau));
                }
            }
        }
        assert!(
            misses.is_empty(),
            "{} of 82 minima missed: {misses:?}",
            misses.len()
        );
        assert!(
            non_lattice.is_empty(),
            "non-lattice offsets: {non_lattice:?}"
        );
    }

    #[test]
    fn refinement_lattice_ties_choose_earliest_and_evaluation_failure_is_reported() {
        let aligner = FiducialAligner::new();
        for (lo, hi, earliest) in [(5.1e-9, 8.9e-9, 5e-9), (-8.9e-9, -5.1e-9, -9e-9)] {
            assert_eq!(aligner.refine(lo, hi, &|_| Some(1.0)).unwrap(), earliest);
        }
        // Golden probes remain answerable; only the final lattice evaluation
        // at the first cell fails, and must retain the loop's error mapping.
        assert_eq!(
            aligner.refine(5.1e-9, 8.9e-9, &|tau| {
                (seconds_to_nanos(tau)? != 5).then_some(1.0)
            }),
            Err(AlignmentFailure::UnstableSupport)
        );
        let no_iterations = FiducialAligner {
            refine_iterations: 0,
            ..aligner
        };
        assert_eq!(
            no_iterations
                .refine(0.0, 1e-3, &|tau| Some(tau * tau))
                .unwrap(),
            0.5e-3
        );
    }

    #[test]
    fn geodesic_angle_matches_hand_worked_values() {
        let zero = geodesic_angle(&about_z(0.3), &about_z(0.3)).expect("finite");
        assert!(zero.abs() < 1e-15, "identical rotations gave {zero:e}");
        let quarter =
            geodesic_angle(&about_z(0.0), &about_z(core::f64::consts::FRAC_PI_2)).expect("finite");
        assert!(
            (quarter - core::f64::consts::FRAC_PI_2).abs() < 1e-12,
            "90° apart gave {quarter}"
        );
        // Order does not matter, and the answer folds into [0, π]: 350° apart
        // one way is 10° the other.
        let a = about_z(0.0);
        let b = about_z(350.0_f64.to_radians());
        let ab = geodesic_angle(&a, &b).expect("finite");
        let ba = geodesic_angle(&b, &a).expect("finite");
        assert!((ab - 10.0_f64.to_radians()).abs() < 1e-12, "{ab}");
        assert!((ab - ba).abs() < 1e-15);
    }

    #[test]
    fn geodesic_angle_is_immune_to_the_unit_norm_defect_acos_amplifies() {
        // Regression values: a relative quaternion whose norm is
        // 1 − 7.4e-12 instead of 1. `atan2` reads the vector part it was
        // handed; `acos` turns the norm defect into a spurious ~7.7e-6 rad.
        let defect = 7.4e-12_f64;
        let dot = 1.0 - defect;
        let spurious = 2.0 * dot.acos();
        assert!(
            (spurious - 7.697e-6).abs() < 1e-8,
            "the acos form gives {spurious:e} rad from a {defect:e} norm defect"
        );
        // The atan2 form on the same information: |v| is (numerically) zero,
        // so the angle is zero, and it is scale-invariant in (|v|, w) so the
        // norm defect cannot reach it at all.
        let r = about_z(3.5e-3);
        let same = geodesic_angle(&r, &r).expect("finite");
        assert_eq!(same, 0.0, "atan2 form is exactly zero");
        // And the naive form is not, even on *bit-identical* inputs: the dot
        // product is `1 − ε` with ε the f64 epsilon, and acos turns that into
        // ~3·10⁻⁸ rad out of nothing at all. Measured, not asserted from
        // theory.
        let naive = naive_geodesic(&r, &r);
        assert!(
            naive > 1e-8,
            "the acos form manufactures {naive:e} rad from identical inputs"
        );
        assert!(naive < 1e-7, "…and it is {naive:e} rad, as recorded");
    }

    /// A reference buffer of a body circling at 0.3 m/s, sampled at 120 Hz.
    /// The declared envelope covers it with margin — see the integration
    /// test for the justification.
    fn reference(n: usize) -> (PoseBuffer, BodyId) {
        let body = BodyId::new(3);
        let mut buf = PoseBuffer::new().with_motion_envelope(
            PositiveFinite::new(1.0).expect("positive"),
            PositiveFinite::new(2.0).expect("positive"),
            PositiveFinite::new(2.0).expect("positive"),
            PositiveFinite::new(2.0).expect("positive"),
        );
        for i in 0..n {
            let t = Timestamp::from_nanos((i as i64) * 8_333_333);
            buf.ingest(RigidBodySample {
                body,
                stamp: t,
                pose: circle_pose(body, t),
                mean_marker_error: 0.0,
            })
            .expect("valid pose sample");
        }
        (buf, body)
    }

    /// Radius 0.6 m at 0.5 rad/s → 0.3 m/s, yaw along the tangent.
    fn circle_pose(body: BodyId, t: Timestamp) -> Pose<Body, World> {
        let theta = 0.5 * t.as_secs_f64();
        Pose::from_parts(
            body,
            (),
            [0.6 * theta.cos(), 0.6 * theta.sin(), 0.5],
            about_z(theta + core::f64::consts::FRAC_PI_2),
        )
        .expect("finite pose")
    }

    #[test]
    fn a_moving_body_times_an_unstamped_source() {
        let (buf, body) = reference(360);
        let injected = 0.030_f64;
        let observations: Vec<FiducialObservation> = (40..320)
            .map(|i| {
                let true_t = Timestamp::from_nanos((i as i64) * 8_333_333);
                observation(
                    true_t + Duration::from_nanos(30_000_000),
                    circle_pose(body, true_t),
                )
            })
            .collect();
        let est = FiducialAligner::new()
            .align(&observations, &buf, body)
            .expect("a moving body converges");
        let residual = (est.offset_secs - injected).abs();
        assert!(
            residual < 1e-4,
            "recovered {} s, residual {residual:e} s",
            est.offset_secs
        );
        assert!(est.sigma_secs < 5e-3, "σ {} s", est.sigma_secs);
        // The goodness of fit at the recovered offset: comfortably inside the
        // gate that refuses the out-of-bracket case above.
        assert!(
            est.reduced_chi_squared < 1.0,
            "reduced χ² {}",
            est.reduced_chi_squared
        );
        println!(
            "fiducial: offset {:.9} s, residual {residual:e} s, σ {:.3e} s, \
             reduced χ² {:.6}, curvature {:.4e} s⁻², m = {}",
            est.offset_secs,
            est.sigma_secs,
            est.reduced_chi_squared,
            est.curvature,
            est.observations
        );
    }

    #[test]
    fn observations_from_a_different_body_are_rejected() {
        let (buf, expected_body) = reference(360);
        let observed_body = BodyId::new(9);
        let observations: Vec<FiducialObservation> = (40..320)
            .map(|i| {
                let true_t = Timestamp::from_nanos((i as i64) * 8_333_333);
                observation(
                    true_t + Duration::from_millis(30),
                    circle_pose(observed_body, true_t),
                )
            })
            .collect();

        assert!(matches!(
            FiducialAligner::new().align(&observations, &buf, expected_body),
            Err(AlignmentFailure::BodyMismatch {
                expected,
                found: auga_core::FrameInstance::Body(found),
            }) if expected == expected_body && found == observed_body
        ));
    }

    #[test]
    fn a_stationary_body_yields_no_offset() {
        let body = BodyId::new(4);
        let mut buf = PoseBuffer::new().with_motion_envelope(
            PositiveFinite::new(1.0).expect("positive"),
            PositiveFinite::new(2.0).expect("positive"),
            PositiveFinite::new(2.0).expect("positive"),
            PositiveFinite::new(2.0).expect("positive"),
        );
        let still = Pose::<Body, World>::from_parts(body, (), [1.0, 2.0, 0.5], about_z(0.25))
            .expect("finite pose");
        for i in 0..360 {
            buf.ingest(RigidBodySample {
                body,
                stamp: Timestamp::from_nanos((i as i64) * 8_333_333),
                pose: still,
                mean_marker_error: 0.0,
            })
            .expect("valid pose sample");
        }
        let observations: Vec<FiducialObservation> = (40..320)
            .map(|i| {
                observation(
                    Timestamp::from_nanos((i as i64) * 8_333_333) + Duration::from_millis(30),
                    still,
                )
            })
            .collect();
        // Nothing moved, so nothing in the data depends on time: there is no
        // offset to be had and the estimator must say so.
        let outcome = FiducialAligner::new().align(&observations, &buf, body);
        assert!(
            matches!(
                outcome,
                Err(AlignmentFailure::ObjectiveFlat)
                    | Err(AlignmentFailure::MinimumAtBracketEdge)
                    | Err(AlignmentFailure::SigmaAboveLimit { .. })
            ),
            "a stationary body must not produce an offset, got {outcome:?}"
        );
    }

    #[test]
    fn too_few_observations_is_refused() {
        let (buf, body) = reference(360);
        let one = [observation(
            Timestamp::from_nanos(500_000_000),
            circle_pose(body, Timestamp::from_nanos(500_000_000)),
        )];
        assert!(matches!(
            FiducialAligner::new().align(&one, &buf, body),
            Err(AlignmentFailure::TooFewObservations { have: 1, .. })
        ));
    }

    #[test]
    fn bracket_rejects_nanoseconds_outside_the_signed_timeline() {
        let aligner = FiducialAligner::new();
        assert!(matches!(
            aligner.with_bracket(f64::MAX, 200),
            Err(ClockError::MappingOutOfRange("fiducial search bracket"))
        ));
        assert_eq!(aligner.search_bound_secs(), DEFAULT_SEARCH_BOUND_SECS);
        assert_eq!(seconds_to_nanos(i64::MIN as f64 / 1e9), Some(i64::MIN));
        assert_eq!(seconds_to_nanos(-(i64::MIN as f64) / 1e9), None);
        assert_eq!(shift(Timestamp::from_nanos(i64::MIN), 1e-9), None);
    }

    #[test]
    fn bracket_rejects_zero_nanosecond_or_repeated_grid_steps() {
        let aligner = FiducialAligner::new();
        assert!(aligner.with_bracket(1e-12, 200).is_err());
        assert!(aligner.with_bracket(0.4e-9, 200).is_err());
        assert!(aligner.with_bracket(1e-6, 10_000).is_err());
    }

    #[test]
    fn bracket_rejects_curvature_probes_below_nanosecond_resolution() {
        // The two-nanosecond grid points are distinct, but the curvature
        // probe is step / 8 = 0.25 ns and therefore collapses onto τ when
        // shifted onto the timestamp timeline.
        assert!(FiducialAligner::new().with_bracket(2e-9, 2).is_err());
    }

    #[test]
    fn bracket_rejects_unreasonably_many_steps() {
        assert!(FiducialAligner::new().with_bracket(1.0, 1_000_001).is_err());
    }

    #[test]
    fn support_reservation_refuses_unallocatable_capacity() {
        assert!(matches!(
            reserve_support(usize::MAX),
            Err(AlignmentFailure::AllocationFailed)
        ));
    }

    #[test]
    fn an_offset_outside_the_bracket_is_refused_not_clamped() {
        let (buf, body) = reference(360);
        // 300 ms of latency, far outside the ±100 ms default bracket.
        let observations: Vec<FiducialObservation> = (40..320)
            .map(|i| {
                let true_t = Timestamp::from_nanos((i as i64) * 8_333_333);
                observation(
                    true_t + Duration::from_millis(300),
                    circle_pose(body, true_t),
                )
            })
            .collect();
        let outcome = FiducialAligner::new().align(&observations, &buf, body);
        assert!(
            matches!(
                outcome,
                Err(AlignmentFailure::MinimumAtBracketEdge)
                    | Err(AlignmentFailure::NoCommonSupport { .. })
                    | Err(AlignmentFailure::ResidualsInconsistent { .. })
            ),
            "got {outcome:?}"
        );
    }

    #[test]
    fn alignment_is_deterministic() {
        let (buf, body) = reference(360);
        let observations: Vec<FiducialObservation> = (40..320)
            .map(|i| {
                let true_t = Timestamp::from_nanos((i as i64) * 8_333_333);
                observation(
                    true_t + Duration::from_millis(30),
                    circle_pose(body, true_t),
                )
            })
            .collect();
        let a = FiducialAligner::new()
            .align(&observations, &buf, body)
            .expect("converges");
        let b = FiducialAligner::new()
            .align(&observations, &buf, body)
            .expect("converges");
        assert_eq!(a.offset_secs.to_bits(), b.offset_secs.to_bits());
        assert_eq!(a.sigma_secs.to_bits(), b.sigma_secs.to_bits());
    }

    /// The 120 Hz sample period of every buffer here, nanoseconds.
    const DT_NS: i64 = 8_333_333;

    fn about_x(angle: f64) -> Rotation {
        Rotation::from_axis_angle([1.0, 0.0, 0.0], angle).expect("valid axis")
    }

    #[test]
    fn bracket_accepts_valid_searches_and_ignores_inadmissible_arguments() {
        let default = FiducialAligner::new();
        let fine = default.with_bracket(0.05, 100).expect("1 ms grid");
        assert_eq!(fine.search_bound_secs(), 0.05);
        assert_eq!(fine.coarse_steps, 100);
        // The largest admissible grid is accepted, not refused.
        let densest = default
            .with_bracket(1.0, MAX_COARSE_STEPS)
            .expect("2 µs grid");
        assert_eq!(densest.coarse_steps, MAX_COARSE_STEPS);
        // A bracket of ±4e9 s (4e18 ns) still fits the signed timeline.
        let widest = default.with_bracket(4e9, 200).expect("4e7 s grid");
        assert_eq!(widest.search_bound_secs(), 4e9);
        // Non-finite or non-positive bounds and fewer than two steps leave
        // the aligner untouched.
        for (bound_secs, steps) in [
            (-0.05, 200),
            (0.0, 200),
            (f64::INFINITY, 200),
            (f64::NAN, 200),
            (0.05, 1),
        ] {
            assert_eq!(
                default.with_bracket(bound_secs, steps),
                Ok(default),
                "bound {bound_secs}, steps {steps}"
            );
        }
    }

    #[test]
    fn bracket_refuses_a_top_grid_point_that_rounds_off_the_timeline() {
        // A bound two ulps below 2^63 ns, in seconds, chosen so that the
        // bound itself is representable but the top grid point
        // `17 · (2b / 17) − b` rounds up to 2^63 ns.
        let bound_secs = f64::from_bits(0x4201_2e0b_e826_d693);
        let limit_ns = 2.0_f64.powi(63);
        assert!((bound_secs * 1e9).round() < limit_ns);
        let top_secs = 17.0 * (2.0 * bound_secs / 17.0) - bound_secs;
        assert!((top_secs * 1e9).round() >= limit_ns);
        assert_eq!(
            FiducialAligner::new().with_bracket(bound_secs, 17),
            Err(ClockError::MappingOutOfRange("fiducial search grid"))
        );
    }

    #[test]
    fn convergence_limits_are_set_and_read_back() {
        let default = FiducialAligner::new();
        assert_eq!(default.max_sigma_secs(), DEFAULT_MAX_SIGMA_SECS);
        assert_eq!(
            default.max_reduced_chi_squared(),
            DEFAULT_MAX_REDUCED_CHI_SQUARED
        );
        assert_eq!(default.with_max_sigma_secs(2e-3).max_sigma_secs(), 2e-3);
        assert_eq!(
            default
                .with_max_reduced_chi_squared(2.5)
                .max_reduced_chi_squared(),
            2.5
        );
        for ignored in [-1e-3, 0.0, f64::INFINITY, f64::NAN] {
            assert_eq!(default.with_max_sigma_secs(ignored), default, "{ignored}");
            assert_eq!(
                default.with_max_reduced_chi_squared(ignored),
                default,
                "{ignored}"
            );
        }
    }

    #[test]
    fn minimum_observation_count_is_configurable_and_inclusive() {
        let (buf, body) = reference(360);
        let observed = |i: i64| {
            let true_t = Timestamp::from_nanos(i * DT_NS);
            observation(
                true_t + Duration::from_millis(30),
                circle_pose(body, true_t),
            )
        };
        let two = [observed(100), observed(200)];
        assert_eq!(
            FiducialAligner::new()
                .with_min_observations(3)
                .align(&two, &buf, body),
            Err(AlignmentFailure::TooFewObservations { have: 2, need: 3 })
        );
        // Fewer than two is not a usable minimum and is ignored.
        assert_eq!(
            FiducialAligner::new()
                .with_min_observations(1)
                .align(&two, &buf, body),
            Err(AlignmentFailure::TooFewObservations {
                have: 2,
                need: DEFAULT_MIN_OBSERVATIONS
            })
        );
        // Exactly the default minimum, every one answerable across the
        // bracket, is enough.
        let eight: Vec<FiducialObservation> = (0..8).map(|k| observed(40 + 35 * k)).collect();
        let est = FiducialAligner::new()
            .align(&eight, &buf, body)
            .expect("eight supported observations meet the minimum");
        assert_eq!(est.observations, 8);
        assert!((est.offset_secs - 0.030).abs() < 1e-4, "{est:?}");
    }

    /// θ(t) = 0.5 t + 0.1 t²: the circle of [`circle_pose`] speeding up, so
    /// that χ² is not symmetric about its minimum.
    fn accelerating_pose(body: BodyId, t: Timestamp) -> Pose<Body, World> {
        let s = t.as_secs_f64();
        let theta = 0.5 * s + 0.1 * s * s;
        Pose::from_parts(
            body,
            (),
            [0.6 * theta.cos(), 0.6 * theta.sin(), 0.5],
            about_z(theta + core::f64::consts::FRAC_PI_2),
        )
        .expect("finite pose")
    }

    /// χ²(τ) written out from its definition, independently of
    /// `chi_squared`, as its (translational, rotational) parts: Euclidean
    /// translation residual and the angle of the relative rotation (composed
    /// with `Rotation::then`, read off as `2·atan2(|v|, |w|)`), each over the
    /// `hypot` of the reference's and the observer's σ.
    fn oracle_chi_squared_parts(
        observations: &[FiducialObservation],
        buf: &PoseBuffer,
        body: BodyId,
        tau: f64,
    ) -> (f64, f64) {
        let shift_ns = (tau * 1e9).round() as i64;
        observations
            .iter()
            .map(|o| {
                let answer = buf
                    .at(body, o.stamp - Duration::from_nanos(shift_ns))
                    .expect("answerable across the bracket");
                let [x0, y0, z0] = o.pose.translation();
                let [x1, y1, z1] = answer.pose.translation();
                let dp = (x0 - x1).hypot(y0 - y1).hypot(z0 - z1);
                let [w, x, y, z] = o
                    .pose
                    .rotation()
                    .inverse()
                    .then(&answer.pose.rotation())
                    .quaternion();
                let dr = 2.0 * x.hypot(y).hypot(z).atan2(w.abs());
                let st = dp / answer.sigma_t.get().hypot(o.sigma_t.get());
                let sr = dr / answer.sigma_r.get().hypot(o.sigma_r.get());
                (st.powi(2), sr.powi(2))
            })
            .fold((0.0, 0.0), |(t, r), (st2, sr2)| (t + st2, r + sr2))
    }

    fn relative_error(got: f64, want: f64) -> f64 {
        ((got - want) / want).abs()
    }

    #[test]
    fn estimate_matches_an_independent_objective() {
        let body = BodyId::new(3);
        let mut buf = PoseBuffer::new().with_motion_envelope(
            PositiveFinite::new(1.0).expect("positive"),
            PositiveFinite::new(2.0).expect("positive"),
            PositiveFinite::new(2.0).expect("positive"),
            PositiveFinite::new(2.0).expect("positive"),
        );
        for i in 0..360 {
            let t = Timestamp::from_nanos(i * DT_NS);
            buf.ingest(RigidBodySample {
                body,
                stamp: t,
                pose: accelerating_pose(body, t),
                mean_marker_error: 0.0,
            })
            .expect("valid pose sample");
        }
        // Off-grid 30.4 ms latency, and an observer whose attitude is tilted
        // 10 µrad about its own x axis, so χ² keeps a rotational residual at
        // its minimum.
        let sigma = PositiveFinite::new(2e-5).expect("positive");
        let observations: Vec<FiducialObservation> = (40..320)
            .map(|i| {
                let true_t = Timestamp::from_nanos(i * DT_NS);
                let truth = accelerating_pose(body, true_t);
                FiducialObservation {
                    stamp: true_t + Duration::from_nanos(30_400_000),
                    pose: Pose::from_parts(
                        body,
                        (),
                        truth.translation(),
                        about_x(1e-5).then(&truth.rotation()),
                    )
                    .expect("finite pose"),
                    sigma_t: sigma,
                    sigma_r: sigma,
                }
            })
            .collect();
        let aligner = FiducialAligner::new();
        let est = aligner
            .align(&observations, &buf, body)
            .expect("a moving body converges");
        let chi2 = |tau: f64| {
            let (translational, rotational) =
                oracle_chi_squared_parts(&observations, &buf, body, tau);
            translational + rotational
        };
        let tau = est.offset_secs;

        assert_eq!(est.observations, 280);
        // The injected latency, to the refinement's sub-nanosecond bracket,
        // and a minimum of the independent objective.
        assert!((tau - 0.0304).abs() < 1e-8, "offset {tau}");
        let at_minimum = chi2(tau);
        for probe in [-1e-5, -1e-6, 1e-6, 1e-5] {
            assert!(
                chi2(tau + probe) >= at_minimum,
                "χ²({tau} + {probe}) = {} < χ²({tau}) = {at_minimum}",
                chi2(tau + probe)
            );
        }

        // Reduced χ²: χ²(τ*) over 2 residuals per observation. The tilt
        // keeps the rotational part non-zero (it dominates).
        let (_, rotational) = oracle_chi_squared_parts(&observations, &buf, body, tau);
        assert!(rotational > 0.5 * at_minimum, "rotational χ² {rotational}");
        assert!(
            relative_error(est.reduced_chi_squared, at_minimum / 560.0) < 1e-9,
            "reduced χ² {} vs {}",
            est.reduced_chi_squared,
            at_minimum / 560.0
        );

        // Curvature: central second difference with the documented probe of
        // one eighth of the 1 ms coarse step. The objective is neither
        // quadratic (the probe width matters) nor symmetric about τ*.
        let step = 2.0 * DEFAULT_SEARCH_BOUND_SECS / DEFAULT_COARSE_STEPS as f64;
        let second_difference =
            |h: f64| (chi2(tau - h) - 2.0 * at_minimum + chi2(tau + h)) / (h * h);
        let curvature = second_difference(step / 8.0);
        for wider in [step, 8.0 * step] {
            assert!(relative_error(second_difference(wider), curvature) > 1e-2);
        }
        assert!(relative_error(chi2(tau - step / 8.0), chi2(tau + step / 8.0)) > 1e-3);
        assert!(
            relative_error(est.curvature, curvature) < 1e-9,
            "curvature {} vs {curvature}",
            est.curvature
        );
        assert!(
            relative_error(est.sigma_secs, (2.0 / curvature).sqrt()) < 1e-9,
            "σ {} vs {}",
            est.sigma_secs,
            (2.0 / curvature).sqrt()
        );

        // The σ and reduced-χ² gates are inclusive limits.
        assert_eq!(
            aligner
                .with_max_sigma_secs(est.sigma_secs)
                .align(&observations, &buf, body),
            Ok(est)
        );
        assert_eq!(
            aligner
                .with_max_sigma_secs(est.sigma_secs / 2.0)
                .align(&observations, &buf, body),
            Err(AlignmentFailure::SigmaAboveLimit {
                sigma_secs: est.sigma_secs,
                limit_secs: est.sigma_secs / 2.0,
            })
        );
        assert_eq!(
            aligner
                .with_max_reduced_chi_squared(est.reduced_chi_squared)
                .align(&observations, &buf, body),
            Ok(est)
        );
    }

    #[test]
    fn a_tied_coarse_minimum_takes_the_earliest_grid_point() {
        // At rest at the origin with identity attitude until sample 120, then
        // accelerating along x at 1 m/s². Observations at rest, stamped on
        // the reference timeline, up to sample 114: χ² is exactly zero for
        // every τ ≥ (114 − 120) · DT ≈ −50 ms, i.e. on a plateau of tied
        // grid points running to the bracket's upper edge.
        let body = BodyId::new(5);
        let mut buf = PoseBuffer::new().with_motion_envelope(
            PositiveFinite::new(1.0).expect("positive"),
            PositiveFinite::new(2.0).expect("positive"),
            PositiveFinite::new(2.0).expect("positive"),
            PositiveFinite::new(2.0).expect("positive"),
        );
        let stop_secs = Timestamp::from_nanos(120 * DT_NS).as_secs_f64();
        for i in 0..=156 {
            let t = Timestamp::from_nanos(i * DT_NS);
            let moving = (t.as_secs_f64() - stop_secs).max(0.0);
            buf.ingest(RigidBodySample {
                body,
                stamp: t,
                pose: Pose::from_parts(
                    body,
                    (),
                    [0.5 * moving * moving, 0.0, 0.0],
                    Rotation::identity(),
                )
                .expect("finite pose"),
                mean_marker_error: 0.0,
            })
            .expect("valid pose sample");
        }
        let rest = Pose::<Body, World>::from_parts(body, (), [0.0; 3], Rotation::identity())
            .expect("finite pose");
        let observations: Vec<FiducialObservation> = (20..=114)
            .map(|i| observation(Timestamp::from_nanos(i * DT_NS), rest))
            .collect();
        // The earliest tied grid point is interior, so the search refines
        // into the plateau and finds it flat. Taking the last tied point
        // would instead land on the bracket edge.
        assert_eq!(
            FiducialAligner::new().align(&observations, &buf, body),
            Err(AlignmentFailure::ObjectiveFlat)
        );
    }

    #[test]
    fn geodesic_angle_agrees_with_the_dot_product_form_off_axis() {
        // Oblique, non-commuting rotations whose pairwise angles keep `acos`
        // well-conditioned (no pair is near-identical), so the naive form is
        // an adequate oracle.
        let rotations = [
            Rotation::from_axis_angle([0.3, -0.5, 0.8], 1.1).expect("valid axis"),
            Rotation::from_axis_angle([-0.7, 0.2, 0.4], 2.3).expect("valid axis"),
            Rotation::from_axis_angle([0.1, 0.9, -0.3], -1.7).expect("valid axis"),
            Rotation::from_quaternion(0.2, -0.4, 0.6, 0.66).expect("non-zero"),
        ];
        for (i, a) in rotations.iter().enumerate() {
            for (j, b) in rotations.iter().enumerate() {
                if i == j {
                    continue;
                }
                let got = geodesic_angle(a, b).expect("unit rotations");
                let want = naive_geodesic(a, b);
                assert!(
                    want > 0.5 && (got - want).abs() < 1e-12,
                    "pair ({i}, {j}): {got} vs {want}"
                );
            }
        }
    }

    #[test]
    fn geodesic_angle_of_a_half_turn_is_pi_about_each_axis_and_sign() {
        let identity = Rotation::identity();
        for axis in 1..4 {
            for sign in [1.0, -1.0] {
                let mut q = [0.0; 4];
                q[axis] = sign;
                let half = Rotation::from_quaternion(q[0], q[1], q[2], q[3]).expect("unit");
                assert_eq!(
                    geodesic_angle(&identity, &half),
                    Some(core::f64::consts::PI),
                    "axis {axis}, sign {sign}"
                );
                assert_eq!(
                    geodesic_angle(&half, &identity),
                    Some(core::f64::consts::PI),
                    "axis {axis}, sign {sign}, reversed"
                );
            }
        }
    }

    #[test]
    fn distance_is_euclidean_in_all_three_axes() {
        // A 3-4-12 displacement: √(9 + 16 + 144) = 13.
        assert_eq!(distance([1.0, 2.0, 3.0], [4.0, 6.0, 15.0]), 13.0);
    }

    #[test]
    fn seconds_below_the_signed_timeline_do_not_saturate() {
        // -1e10 s = -1e19 ns, below i64::MIN ≈ -9.22e18 ns.
        assert_eq!(seconds_to_nanos(-1e10), None);
        assert_eq!(shift(Timestamp::ORIGIN, -1e10), None);
    }
}
