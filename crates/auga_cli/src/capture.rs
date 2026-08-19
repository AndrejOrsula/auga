//! Ground-truth capture: wand-pose stream → uncertainty-bearing contact
//! points in the mocap frame.
//!
//! Reads a recorded `AUGASES` session, a pivot artifact
//! ([`crate::pivot_artifact`]) and a capture config, and emits dwell-detected
//! ground-truth contact points, each carrying its σ_gt. Held-out
//! wand points remain evaluation-only.
//!
//! # Tip trajectory
//!
//! For each tracking-valid [`RigidBodySample`] of the wand body (the body id
//! comes from the pivot artifact, which recorded which body it calibrated),
//! the tip position is `R·p + t` in the mocap/world frame, with `p` the
//! artifact's fitted tip offset. Invalid frames are already absent by the
//! seam contract.
//!
//! # Dwell detection
//!
//! A contact point is a **dwell**: the tip stationary within a configured
//! radius for a configured minimum duration. The exact rule, anchored so it
//! is reproducible from the config with no hidden defaults:
//!
//! - A candidate dwell starts at an *anchor* sample and extends over
//!   consecutive samples while (a) each next sample lies within
//!   `dwell.radius_m` of the **anchor** position and (b) the timestamp gap
//!   to the previous sample does not exceed `dwell.max_gap_s`. **At a gap
//!   of exactly `max_gap_s` the outcome depends on the literal you wrote**
//!   — see below; do not design a capture around that equality.
//! - A gap larger than `max_gap_s` always **closes** the candidate — an
//!   occlusion gap is never silently bridged; the samples after the gap
//!   start a new candidate, so a dwell interrupted by a long occlusion
//!   yields **two** candidates, each tested independently (either may then
//!   fail the duration/count gates and emit nothing).
//! - A closed candidate becomes a contact point only if its duration
//!   (`t_last − t_first`) is at least `dwell.min_duration_s` **and** it
//!   contains at least `dwell.min_samples` samples. Otherwise the scan
//!   re-anchors at the sample after the previous anchor, so a moving
//!   lead-in cannot mask a genuine dwell behind it.
//! - An accepted candidate's point is the **centroid** of its samples; its
//!   scatter is the RMS distance of the samples from that centroid.
//!
//! All four parameters come from the config; none has a default that could
//! silently loosen the definition.
//!
//! ## The gap comparison is not exact at its own boundary
//!
//! The gap is compared in seconds: an integer-nanosecond span is converted
//! by [`Duration::as_secs_f64`](auga_core::Duration::as_secs_f64), which is
//! `ns as f64 * 1e-9`, and `1e-9` is not representable in binary. So a gap
//! of *exactly* `max_gap_s` nanoseconds can convert to a value strictly
//! **above** the literal parsed from the config, and the candidate splits
//! where this documentation's "does not exceed" would keep it. Which way it
//! goes is a property of the decimal you wrote, not of the duration.
//!
//! Measured through the binary, two 30-sample halves separated by exactly
//! `max_gap_s`, `min_duration_s = 0.25 s`, `min_samples = 5`, 10 ms
//! spacing — so every literal below is above the sample spacing and the
//! gap under test is the only thing that can close a candidate:
//!
//! | `max_gap_s` | 0.05 | 0.1 | 0.2 | 0.25 | 0.5 | 0.3 | 0.6 | 0.7 | 0.011 | 0.013 |
//! |---|---|---|---|---|---|---|---|---|---|---|
//! | gap kept? | yes | yes | yes | yes | yes | **no** | **no** | **no** | **no** | **no** |
//!
//! Each row was checked against a control that removes the mechanism — the
//! same config over one contiguous run with no separating gap — which
//! yields a single point throughout. A literal at or below the sample
//! spacing would make the whole table vacuous: at `max_gap_s = 0.009` with
//! this 10 ms spacing nothing is published either way, because every
//! ordinary inter-sample gap already exceeds the bound.
//!
//! No proportion is quoted: how often it happens depends entirely on which
//! literals you sample, and independent samplings of that question have
//! disagreed. Treat the boundary as **undefined** and choose a `max_gap_s`
//! that is not equal to a gap you expect. `min_duration_s` is converted the
//! same way, but its comparison is `>=` and the conversion has not been
//! observed to land below the literal, so a duration of exactly
//! `min_duration_s` has not been seen to be rejected.
//!
//! ## What `radius_m` also decides: the resolution limit
//!
//! `radius_m` is not only a stationarity tolerance — it is **the minimum
//! separation at which two distinct contacts can be told apart**, and that
//! is the more consequential reading of the number.
//!
//! Two real contacts closer together than `radius_m`, with no transit
//! sample recorded between them **and no gap between them longer than
//! `max_gap_s`**, satisfy the rule as a single candidate: every sample of
//! both lies within `radius_m` of the anchor. They are then emitted as
//! **one** point at the centroid of the pair — a position where the tip
//! never rested, and which may sit further from every recorded sample than
//! the scatter of any genuine dwell. Measured at `radius_m = 5 mm`,
//! `min_duration_s = 0.5 s`, `min_samples = 5`, `max_gap_s = 50 ms`,
//! 100 Hz, `mean_marker_error = 0.1 mm`, a pivot residual of 0 and
//! `penetration_m = 3 mm`, on two 60-sample contacts 4 mm apart separated
//! by a 10 ms gap: one point, 120 samples, 1.19 s, whose position is 2.0 mm
//! from the nearest sample of either contact — 0.554 of that point's own
//! σ_gt, so the merged point is *covered* by its σ, but the two contacts
//! are gone. Both halves of that input vector matter: lift the wand for
//! 100 ms between the two contacts and the same pair yields **two** points
//! instead of one, and at a 1 mm marker residual the ratio is 0.534 rather
//! than 0.554.
//!
//! **A sweep that never stops is not merged — it is multiplied.** The
//! radius test is against the anchor, so a moving tip leaves the anchor's
//! neighbourhood and starts a fresh candidate roughly every `radius_m` of
//! travel: the traverse is published as a row of points at positions the
//! tip only passed through, and the stratum's coverage row counts every one
//! of them.
//!
//! **How many points, and whether any are published at all, is not a
//! property of the configuration — no count, spacing or speed threshold is
//! quoted here.** What decides a candidate is how long the tip stays within
//! `radius_m` **of the anchor**: net displacement from one sample, not
//! distance travelled, and not speed. The two are different quantities, and
//! the difference is not a corner case — a tip circling inside the anchor's
//! radius never leaves it at any speed. Measured at `radius_m = 5 mm`,
//! `min_duration_s = 0.5 s`, `min_samples = 5`, 100 Hz, on a 2 mm-radius
//! circle of 300 samples: **one** point at 10, at 100 and at 500 mm/s,
//! having travelled 30 mm, 296 mm and 1135 mm respectively.
//!
//! For a traverse that does leave the radius, how many samples fit inside
//! it before it does depends on the step size — speed × sample interval —
//! and whether that many clears both gates depends on `min_duration_s` and
//! `min_samples` together. No single speed separates "dropped" from
//! "multiplied": at 100 Hz with `min_samples = 5` a 9.9 mm/s traverse
//! published points, while the same speed at a 30 ms sample interval, and
//! 8.5 mm/s at `min_samples = 60`, published none. And where a traverse
//! sits near the inclusive radius comparison's tie point, the outcome is
//! decided by rounding in the trajectory's own coordinates rather than by
//! the configuration: holding every named parameter of one 60 mm sweep
//! fixed and varying only how the coordinates are computed in `f64`, the
//! published count and the spacing between published points both moved.
//! Read the mechanism from this paragraph, not a number.
//!
//! Two consequences a caller must plan around, neither of which the tool
//! can detect for itself:
//!
//! - **Coverage miscounts, in both directions.** Below the resolution limit
//!   the stratum row records one capture where two contacts happened; for
//!   a traverse it records a capture — sometimes several — where **no**
//!   contact happened at all.
//! - **A merged point's position has no measurement support.** Its scatter
//!   (and so its σ_gt) does grow with the separation, so it is not a
//!   fabricated number; it is a real interval around a place the tip never
//!   was.
//!
//! Choose `radius_m` accordingly: it must exceed the tracking jitter of a
//! genuine dwell and stay below the closest spacing of the intended sampling
//! plan. This is inherent to any radius-plus-duration dwell rule, not a
//! deficiency of this implementation.
//!
//! # σ_gt composition — the load-bearing part
//!
//! Every emitted point carries `σ_gt` composed from three named components:
//!
//! - **tracking** — `√(scatter² + m̄²)`, where `scatter` is the dwell's
//!   positional RMS about its centroid and `m̄` is the mean of the samples'
//!   [`mean_marker_error`](RigidBodySample::mean_marker_error). The scatter
//!   is deliberately **not** reduced by `√n`: tracking error within a dwell
//!   is not assumed independent sample-to-sample, so the centroid is not
//!   credited with averaging it away.
//!
//!   **`mean_marker_error` is a proxy, not a tip σ.** It is the tracker's
//!   mean *marker* residual for the rigid body — a fit-quality number about
//!   the marker cloud, in metres, which this rule reuses as though it were a
//!   positional standard deviation of the tip. It is not that. In
//!   particular the tip sits at the end of a lever arm from the body origin
//!   — the artifact's own `‖tip_offset_m‖`, so the number is in front of the
//!   reader rather than assumed — and the body's *orientation* error is
//!   amplified into tip position by roughly that arm length, which **this
//!   term does not model at all**.
//!   - **pivot** — the artifact's RMS pivot residual, **which is a floor on
//!   the pivot contribution and not a bound on it.**
//!
//!   The residual measures how consistently the pivot samples fit; it does
//!   *not* bound how wrong the fitted tip offset is. So a
//!   near-degenerate but *accepted* artifact can drive a σ_gt that is an
//!   order of magnitude too small with nothing in the arithmetic saying so.
//!   The observability measure `λ_min` is therefore carried into the output
//!   header as
//!   [`rotation_spread`](PivotArtifactIdentity::rotation_spread), so a
//!   consumer can see it — this tool reports it and never acts on it.
//!   The configured value is carried into every point
//!   and echoed in the output header — the tool never invents it.
//!
//! Composition rule: **sum in quadrature**,
//! `σ_gt = √(tracking² + pivot² + penetration²)`. Under the same stated model the tracking
//! sub-components (dwell scatter, marker residual) are composed in
//! quadrature too.
//!
//! Taking the two caveats above together: the composed σ_gt is honest about
//! *what it composed*, and every component is carried named into the output
//! so none of it is opaque — but it is a **lower bound** on the true
//! ground-truth uncertainty, not an estimate of it, for as long as the pivot
//! term is a residual and the tracking term is a marker-fit proxy.
//! An accuracy claim smaller than its own ground-truth uncertainty is not a claim;
//! a consumer must therefore read
//! `rotation_spread` alongside σ_gt rather than σ_gt alone.
//!
//! # The stratified plan
//!
//! The default plan covers ~200 points per pass: a stratified grid over the bed plus
//! deliberate clusters on the hard cases. The plan is declared in config —
//! a `rows × cols` grid over a configured bed extent with a per-cell target,
//! plus named cluster regions — and is **reproducible from config**, not
//! hardcoded. Stratum assignment is by the point's `(x, y)`:
//!
//! - cluster regions are checked first, in declaration order (a cluster is
//!   a deliberate oversampling *within* the bed, so it wins over the grid
//!   cell beneath it);
//! - otherwise the grid cell containing the point: the index is
//!   `⌊(v − min)/width⌋` clamped to the last cell, with
//!   `width = (max − min)/count`, so the bed's max edges are closed and the
//!   extent is fully covered; columns index `x`, rows index `y`. **That is
//!   the rule — it is arithmetic on `f64`, not an interval convention**, and
//!   a point sitting exactly on an interior boundary may land in either
//!   neighbouring cell. A dyadic width is not enough to avoid it: the
//!   **origin** participates too, through `v − min`. Measured on
//!   `x ∈ [0.4, 2.4]` with 2 columns — width exactly 1.0, the same width and
//!   column count as this crate's own test fixture — the interior boundary
//!   assigns to column **0**, not 1; and on `x ∈ [1.83, 3.785]` with 13
//!   columns, `x_min + width·4` assigns to column **3**, not 4. Both cells are
//!   planned strata, so nothing is lost or unplanned; a coverage row is
//!   simply credited to the neighbour. Do not rely on `[min, next)`
//!   half-openness at an exact boundary;
//! - otherwise the point is **unplanned** — reported as such, never
//!   dropped. The plan is a plan, not a filter: capture is never rejected
//!   for deviating from it; the deviation is what gets reported.

use std::io::Write;
use std::path::Path;

use auga_core::{BodyId, Payload, RigidBodySample, SessionEvent, Timestamp};
use auga_io::session::SessionReplayer;
use serde::{Deserialize, Serialize};

use crate::pivot_artifact::{ArtifactError, PivotArtifact, SessionIdentity};

/// The ground-truth output format version this build writes.
pub const OUTPUT_FORMAT_VERSION: u32 = 1;

// Errors

/// Why a ground-truth capture produced no output. Every refusal is named.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum CaptureError {
    /// The capture config file could not be read.
    #[error("cannot read capture config {path}: {message}")]
    ConfigRead {
        /// The path that failed.
        path: String,
        /// The underlying I/O error.
        message: String,
    },
    /// The capture config is not the TOML this tool defines.
    #[error("invalid capture config {path}: {message}")]
    ConfigParse {
        /// The path that failed.
        path: String,
        /// The TOML error.
        message: String,
    },
    /// The penetration σ term is absent from the config.
    #[error(
        "refused: the capture config has no `[sigma] penetration_m` — the \
         probe-penetration sigma is measured per material and must be supplied explicitly; material-specific penetration characterisation is the source of \
         this number; this tool never invents it"
    )]
    PenetrationSigmaMissing,
    /// The penetration σ term is present but not an explicitly positive
    /// finite number.
    ///
    /// The message misdescribes two of the values it refuses: `nan` and
    /// `inf` are neither zero nor negative, but the text says "a zero or
    /// negative penetration σ is not a credible measurement". The refusal
    /// is right and the wording is wrong — the same defect as the
    /// non-finite `rotation_spread` message in [`crate::pivot_artifact`].
    #[error(
        "refused: `[sigma] penetration_m = {value}` is not an explicitly \
         positive finite number — a zero or negative penetration σ is not a \
         credible measurement ; the value must come from material-specific penetration characterisation"
    )]
    PenetrationSigmaNotPositive {
        /// The offending value.
        value: f64,
    },
    /// A non-σ config field violates its stated bound.
    #[error("invalid capture config {path}: {field}: {reason}")]
    ConfigInvalid {
        /// The path that failed.
        path: String,
        /// The offending field, TOML-path style.
        field: String,
        /// Which bound failed.
        reason: String,
    },
    /// The pivot artifact was refused (missing, tampered, unknown version).
    #[error(transparent)]
    Artifact(#[from] ArtifactError),
    /// The session file could not be read.
    #[error("cannot read session {path}: {message}")]
    SessionRead {
        /// The path that failed.
        path: String,
        /// The underlying I/O error.
        message: String,
    },
    /// The session bytes are not a valid `AUGASES` container.
    #[error("invalid session {path}: {message}")]
    SessionFormat {
        /// The path that failed.
        path: String,
        /// The container error.
        message: String,
    },
    /// The session replays no pose sample for the artifact's wand body.
    #[error(
        "body {body} (the pivot artifact's wand body) has no pose samples \
         in this session (bodies present: {seen})"
    )]
    BodyNotFound {
        /// The body the artifact calibrated.
        body: u32,
        /// Comma-separated ids of the bodies that do appear, or `"none"`.
        seen: String,
    },
    /// A wand sample carries a non-finite position or an invalid marker
    /// residual; nothing is composed from data that is not a measurement.
    #[error(
        "refused: wand sample {index} carries a non-finite tip position or \
         a non-finite/negative mean marker error"
    )]
    InvalidSample {
        /// Zero-based index of the offending sample (in wand-sample order).
        index: usize,
    },
    /// The output could not be serialised or written.
    #[error("cannot write ground-truth output {path}: {message}")]
    OutputWrite {
        /// The path that failed.
        path: String,
        /// The underlying error.
        message: String,
    },
}

// Config: raw (serde) → validated

/// Unknown keys are refused: a typo must not silently drop a bound.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCaptureConfig {
    dwell: RawDwellConfig,
    sigma: Option<RawSigmaConfig>,
    plan: RawPlanConfig,
}

/// Raw `[dwell]` section; every field required, no defaults that could
/// silently loosen the dwell definition.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawDwellConfig {
    radius_m: f64,
    min_duration_s: f64,
    min_samples: usize,
    max_gap_s: f64,
}

/// Raw `[sigma]` section; the penetration term itself is optional **only**
/// so its absence can be refused by name.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSigmaConfig {
    penetration_m: Option<f64>,
}

/// Raw `[plan]` section.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPlanConfig {
    grid: GridPlan,
    #[serde(default)]
    cluster: Vec<ClusterPlan>,
}

/// The validated capture config. `Serialize` so the output header can echo
/// it verbatim — the output's config identity is the content itself.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CaptureConfig {
    /// The dwell definition.
    pub dwell: DwellConfig,
    /// The σ components that come from config: today only penetration.
    pub sigma: SigmaConfig,
    /// The stratified sampling plan.
    pub plan: PlanConfig,
}

/// The validated dwell definition (module docs for the exact semantics).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DwellConfig {
    /// Radius about the anchor sample within which the tip counts as
    /// stationary, metres. Explicitly positive.
    pub radius_m: f64,
    /// Minimum dwell duration `t_last − t_first`, seconds. Explicitly
    /// positive.
    pub min_duration_s: f64,
    /// Minimum number of samples in an accepted dwell, ≥ 1.
    pub min_samples: usize,
    /// Largest permissible timestamp gap between consecutive samples of one
    /// dwell, seconds; a larger gap (occlusion) always splits. Explicitly
    /// positive. A gap of *exactly* this value may split or not depending on
    /// the decimal literal used — the comparison runs through a lossy
    /// nanosecond-to-seconds conversion (module docs).
    pub max_gap_s: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SigmaConfig {
    /// The probe-penetration σ, metres. Required, no default, > 0.
    ///
    /// The validation is **exactly** `is_finite() && > 0.0` — nothing more.
    /// No plausibility band is imposed in either direction: a subnormal
    /// `5e-324` and a nonsensical `3` (metres — TOML integers deserialise as
    /// floats here) both pass. That is deliberate. The value used is echoed into the output header and into
    /// every point, so an implausible one is visible to any reader of the
    /// result rather than buried.
    pub penetration_m: f64,
}

/// The validated stratified plan.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PlanConfig {
    /// The grid stratum family over the bed extent.
    pub grid: GridPlan,
    /// Named cluster regions, checked before the grid in declaration order.
    pub cluster: Vec<ClusterPlan>,
}

/// A `rows × cols` grid over the bed extent with a per-cell target count.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GridPlan {
    /// Bed extent lower `x` bound, metres.
    pub x_min_m: f64,
    /// Bed extent upper `x` bound, metres.
    pub x_max_m: f64,
    /// Bed extent lower `y` bound, metres.
    pub y_min_m: f64,
    /// Bed extent upper `y` bound, metres.
    pub y_max_m: f64,
    /// Number of grid rows (along `y`), ≥ 1.
    pub rows: u32,
    /// Number of grid columns (along `x`), ≥ 1.
    pub cols: u32,
    /// Target captured points per cell.
    pub target_per_cell: u32,
}

/// A named cluster region: a label, a rectangular extent, and a target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClusterPlan {
    /// The cluster's name (unique across clusters; e.g. `crater_rim`).
    pub label: String,
    /// Extent lower `x` bound, metres.
    pub x_min_m: f64,
    /// Extent upper `x` bound, metres.
    pub x_max_m: f64,
    /// Extent lower `y` bound, metres.
    pub y_min_m: f64,
    /// Extent upper `y` bound, metres.
    pub y_max_m: f64,
    /// Target captured points in this cluster.
    pub target: u32,
}

impl CaptureConfig {
    /// Parses and validates a capture config from TOML text.
    ///
    /// # Errors
    pub fn parse(text: &str, path: &Path) -> Result<Self, CaptureError> {
        let path_str = path.display().to_string();
        let raw: RawCaptureConfig =
            toml::from_str(text).map_err(|e| CaptureError::ConfigParse {
                path: path_str.clone(),
                message: e.to_string(),
            })?;

        // The load-bearing refusal first: the penetration σ (module docs).
        let penetration_m = raw
            .sigma
            .and_then(|s| s.penetration_m)
            .ok_or(CaptureError::PenetrationSigmaMissing)?;
        if !(penetration_m.is_finite() && penetration_m > 0.0) {
            return Err(CaptureError::PenetrationSigmaNotPositive {
                value: penetration_m,
            });
        }

        let invalid = |field: &str, reason: String| CaptureError::ConfigInvalid {
            path: path_str.clone(),
            field: field.to_owned(),
            reason,
        };
        let positive = |field: &str, value: f64| {
            if value.is_finite() && value > 0.0 {
                Ok(value)
            } else {
                Err(invalid(
                    field,
                    format!("{value} must be a positive finite number"),
                ))
            }
        };
        let dwell = DwellConfig {
            radius_m: positive("dwell.radius_m", raw.dwell.radius_m)?,
            min_duration_s: positive("dwell.min_duration_s", raw.dwell.min_duration_s)?,
            min_samples: if raw.dwell.min_samples >= 1 {
                raw.dwell.min_samples
            } else {
                return Err(invalid(
                    "dwell.min_samples",
                    "must be at least 1".to_owned(),
                ));
            },
            max_gap_s: positive("dwell.max_gap_s", raw.dwell.max_gap_s)?,
        };

        let extent = |prefix: &str, x0: f64, x1: f64, y0: f64, y1: f64| {
            if !(x0.is_finite() && x1.is_finite() && y0.is_finite() && y1.is_finite()) {
                return Err(invalid(prefix, "extent bounds must be finite".to_owned()));
            }
            if x1 <= x0 || y1 <= y0 {
                return Err(invalid(
                    prefix,
                    format!("extent must be non-empty (x {x0}..{x1}, y {y0}..{y1})"),
                ));
            }
            Ok(())
        };
        let grid = raw.plan.grid;
        extent(
            "plan.grid",
            grid.x_min_m,
            grid.x_max_m,
            grid.y_min_m,
            grid.y_max_m,
        )?;
        if grid.rows < 1 || grid.cols < 1 {
            return Err(invalid(
                "plan.grid",
                format!(
                    "rows ({}) and cols ({}) must be at least 1",
                    grid.rows, grid.cols
                ),
            ));
        }
        let mut labels = std::collections::BTreeSet::new();
        for cluster in &raw.plan.cluster {
            if cluster.label.is_empty() {
                return Err(invalid(
                    "plan.cluster.label",
                    "must not be empty".to_owned(),
                ));
            }
            if !labels.insert(cluster.label.clone()) {
                return Err(invalid(
                    "plan.cluster.label",
                    format!("duplicate cluster label `{}`", cluster.label),
                ));
            }
            extent(
                "plan.cluster",
                cluster.x_min_m,
                cluster.x_max_m,
                cluster.y_min_m,
                cluster.y_max_m,
            )?;
        }

        Ok(Self {
            dwell,
            sigma: SigmaConfig { penetration_m },
            plan: PlanConfig {
                grid,
                cluster: raw.plan.cluster,
            },
        })
    }

    /// Reads and validates a capture config file.
    ///
    /// # Errors
    ///
    /// [`CaptureError::ConfigRead`] plus everything [`Self::parse`] refuses.
    pub fn load(path: &Path) -> Result<Self, CaptureError> {
        let text = std::fs::read_to_string(path).map_err(|e| CaptureError::ConfigRead {
            path: path.display().to_string(),
            message: e.to_string(),
        })?;
        Self::parse(&text, path)
    }
}

// Tip trajectory

/// One tip sample: the wand tip position `R·p + t` at a tracked instant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TipSample {
    /// The sample instant on the session timeline.
    pub stamp: Timestamp,
    /// Tip position in the mocap/world frame, metres.
    pub position_m: [f64; 3],
    /// The tracker's mean marker residual for this sample, metres.
    pub mean_marker_error: f64,
}

/// Extracts the wand tip trajectory from a replayed session: for every
/// [`RigidBodySample`] of `body`, the tip position `R·p + t` with `p` =
/// `tip_offset_m` (body frame). Samples arrive in the container's canonical
/// (time-sorted) order.
///
/// # Errors
///
/// [`CaptureError::BodyNotFound`] when the session has no pose samples for
/// `body` (naming the bodies that do appear);
/// [`CaptureError::InvalidSample`] for a non-finite tip position or a
/// non-finite/negative marker residual.
pub fn tip_trajectory(
    replayer: &SessionReplayer,
    body: BodyId,
    tip_offset_m: [f64; 3],
) -> Result<Vec<TipSample>, CaptureError> {
    let mut tips = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for event in replayer.events() {
        if let SessionEvent::Observation(obs) = event
            && let Payload::Poses(samples) = &obs.payload
        {
            for sample in samples {
                seen.insert(sample.body.get());
                if sample.body == body {
                    tips.push(tip_of(sample, tip_offset_m));
                }
            }
        }
    }
    if tips.is_empty() {
        let seen = if seen.is_empty() {
            "none".to_owned()
        } else {
            seen.iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        };
        return Err(CaptureError::BodyNotFound {
            body: body.get(),
            seen,
        });
    }
    for (index, tip) in tips.iter().enumerate() {
        let finite = tip.position_m.iter().all(|x| x.is_finite());
        if !finite || !tip.mean_marker_error.is_finite() || tip.mean_marker_error < 0.0 {
            return Err(CaptureError::InvalidSample { index });
        }
    }
    Ok(tips)
}

/// The tip sample of one rigid-body sample: `R·p + t`.
fn tip_of(sample: &RigidBodySample, tip_offset_m: [f64; 3]) -> TipSample {
    TipSample {
        stamp: sample.stamp,
        position_m: sample.pose.transform_point(tip_offset_m),
        mean_marker_error: sample.mean_marker_error,
    }
}

// Dwell detection

/// One detected dwell: a contact point candidate with its statistics.
#[derive(Debug, Clone, PartialEq)]
pub struct Dwell {
    /// Centroid of the dwell's tip samples — the contact point, metres.
    pub centroid_m: [f64; 3],
    /// Number of samples in the dwell.
    pub samples: usize,
    /// First sample instant.
    pub t_start: Timestamp,
    /// Last sample instant.
    pub t_end: Timestamp,
    /// RMS distance of the samples from the centroid, metres.
    pub scatter_m: f64,
    /// Mean of the samples' tracker marker residuals, metres.
    pub mean_marker_error_m: f64,
}

/// Detects dwells over a time-ordered tip trajectory (module docs for the
/// exact anchor/gap/acceptance rule). Pure and deterministic.
///
/// # Preconditions
///
/// `samples` must be **non-decreasing in `stamp`**. That rests on the
/// *writer's* convention that a [`RigidBodySample`]'s own clock-corrected
/// `stamp` tracks the `Observation` record it travels in — not on the
/// container's canonical order, which cannot supply it: `AUGASES` orders and
/// re-verifies records by `(record stamp, source_id, seq)`, while
/// [`tip_trajectory`] reads the separate per-sample `stamp` out of the
/// payload, and no code in the container, codec, recorder or replayer
/// compares the two. Nothing here re-sorts, and no code on the capture path
/// inspects sample ordering, so nothing on that path reports a violation.
///
/// ## If the precondition is broken
///
/// **The consequences are not characterised.** They vary with at least: how
/// far a stamp moves, which index it sits at, whether one sample or a run of
/// samples is displaced, the contact's length, and `max_gap_s`,
/// `min_duration_s` and `min_samples`. What follows is a set of measured
/// examples with their parameters. It is not a classification of the
/// surface, and it supports no statement about any configuration not listed
/// — in particular none that the damage is bounded, and none that it falls
/// in a safe direction.
///
/// At least two routes carry a displaced stamp into the output. A backwards step
/// enlarges the gap to the *following* sample; if that gap exceeds
/// `max_gap_s` the candidate closes at the displaced sample, and the pieces
/// then face the ordinary duration and count gates. Separately, `dwell_of`
/// reads a published point's `t_start_ns` and `t_end_ns` off the first and
/// last stamps of the accepted window, so a displaced stamp at either end
/// reaches the file with no gap comparison involved. The `f64::INFINITY`
/// fallback below does not stand outside either route: `checked_duration_since`
/// is a `checked_sub` on `i64` nanoseconds, so a step within `i64` yields
/// `Some(negative)`, while a span large enough to overflow yields `None` and
/// the fallback then **passes** `min_duration_s` instead of failing it.
/// Measured at payload stamps `4.6e18 / -4.6e18 / -9.2e18` ns (record stamps
/// 0/10/20 ms, so the container is canonical and the replayer accepts it),
/// `max_gap_s = 50 ms`, `min_duration_s = 0.3 s`, `min_samples = 3`: one
/// published point, `samples = 3`, `duration_s = inf`.
///
/// Measured at 10 ms spacing, `max_gap_s = 50 ms`, `min_duration_s = 0.3 s`,
/// `min_samples = 30`, over one 60-sample contact spanning 2000–2590 ms
/// (undisturbed: one point, `samples = 60`, window 2000–2590 ms):
///
/// | displaced | back | result |
/// |---|---|---|
/// | index 30 | 40 ms | 1 point, `samples = 60`, window 2000–2590 ms — identical to undisturbed |
/// | index 30 | 41 ms | **0 points** |
/// | index 5 | 100 ms | 1 point, `samples = 54`, window **2060**–2590 ms |
/// | index 45 | 41 ms | 1 point, `samples = 46`, window 2000–**2409** ms |
/// | index 55 | 100 ms | 1 point, `samples = 56`, window 2000–**2450** ms |
/// | index 0 (first) | 40 ms | 1 point, `samples = 60`, window **1960**–2590 ms |
/// | index 59 (last) | 40 ms | 1 point, `samples = 60`, window 2000–**2550** ms |
/// | index 59 (last) | 1 ms | 1 point, `samples = 60`, window 2000–**2589** ms |
///
/// On the same config over one 120-sample contact spanning 2000–3190 ms,
/// index 60 back 100 ms yields **two points** (`samples = 61` and `59`),
/// both at the same position, and the stratum's coverage row counts two
/// captures — one physical contact published as two.
///
/// At 5 ms spacing with `max_gap_s = 20 ms`, `min_duration_s = 0.3 s` and
/// `min_samples = 30`, over one 100-sample contact spanning 1000–1495 ms:
/// index 99 back 1 ms yields `samples = 100`, window 1000–**1494** ms;
/// displacing the *run* of samples 3–99 back 300 ms yields one point,
/// `samples = 97`, window **715–1195** ms, against a contact that ran to
/// 1495 ms. That second result turns on `min_duration_s`: at 0.195 s and
/// below, the same fixture yields `samples = 100` and window 1000–1195 ms
/// instead, because the undisplaced run then clears the duration gate as a
/// single candidate and the scan never re-anchors.
///
/// Every case above was run through the `auga capture ground-truth` binary
/// as well: each exits 0 with an empty stderr, and nothing in the output
/// file marks it. No ordering check exists on the capture path, so nothing
/// reports the violation as such. Every
/// figure here is from a synthetic trajectory; none involves hardware.
///
/// A caller that cannot rely on the writer's convention must sort by `stamp`
/// first — and interleaving is one way to lose it, not a way to keep it.
/// Two sources streaming the **same body** into one container, source 1
/// recording at 0, 10, 20 … ms with payload stamp = record stamp and
/// source 2 at 5, 15, 25 … ms with payload stamp = record stamp − 7 ms:
/// each source's own payload stamps are non-decreasing, the record stamps
/// are strictly increasing and the container is canonical, yet the merge
/// interleaves them into `0, −2, 10, 8, 20, 18, …`. Measured over 120 such
/// samples of one contact spanning 0–595 ms at `max_gap_s = 50 ms`,
/// `min_duration_s = 0.3 s`, `min_samples = 30`: **60** inversions and one
/// point with window 0–**588** ms, 7 ms short; the same fixture at zero skew
/// gives 0 inversions and window 0–595 ms.
///
/// # Complexity
///
/// O(n²) worst case: a failed candidate re-anchors at `anchor + 1` rather
/// than skipping the window, which is what lets a genuine dwell hidden
/// behind a moving lead-in still be found. The pathological case is a long
/// run that never satisfies the duration gate: every candidate is rescanned
/// from the next sample. No wall-clock figure is quoted here because it is
/// not reproducible from the parameters alone — it depends on the host and
/// the build profile, and repeated measurement of n = 20 000 under such a
/// config has returned a different figure each time it has been tried. This
/// is an offline CLI path, not a real-time one.
#[must_use]
pub fn detect_dwells(samples: &[TipSample], config: &DwellConfig) -> Vec<Dwell> {
    let mut dwells = Vec::new();
    let n = samples.len();
    let mut anchor = 0;
    while anchor < n {
        let mut end = anchor;
        while end + 1 < n {
            let next = &samples[end + 1];
            let gap_s = next
                .stamp
                .checked_duration_since(samples[end].stamp)
                .map_or(f64::INFINITY, auga_core::Duration::as_secs_f64);
            if gap_s > config.max_gap_s {
                break; // an occlusion gap always splits — never bridged
            }
            if distance(next.position_m, samples[anchor].position_m) > config.radius_m {
                break;
            }
            end += 1;
        }
        let count = end - anchor + 1;
        let duration_s = samples[end]
            .stamp
            .checked_duration_since(samples[anchor].stamp)
            .map_or(f64::INFINITY, auga_core::Duration::as_secs_f64);
        if duration_s >= config.min_duration_s && count >= config.min_samples {
            dwells.push(dwell_of(&samples[anchor..=end]));
            anchor = end + 1;
        } else {
            anchor += 1;
        }
    }
    dwells
}

/// Euclidean distance between two points, metres.
fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx.mul_add(dx, dy.mul_add(dy, dz * dz)).sqrt()
}

/// The statistics of an accepted dwell window (non-empty by construction).
fn dwell_of(window: &[TipSample]) -> Dwell {
    #[allow(
        clippy::cast_precision_loss,
        reason = "sample counts are far below 2^52"
    )]
    let n = window.len() as f64;
    let mut centroid = [0.0; 3];
    let mut mme = 0.0;
    for sample in window {
        for (c, p) in centroid.iter_mut().zip(sample.position_m) {
            *c += p;
        }
        mme += sample.mean_marker_error;
    }
    for c in &mut centroid {
        *c /= n;
    }
    mme /= n;
    let mut sum_sq = 0.0;
    for sample in window {
        let d = distance(sample.position_m, centroid);
        sum_sq += d * d;
    }
    Dwell {
        centroid_m: centroid,
        samples: window.len(),
        t_start: window[0].stamp,
        t_end: window[window.len() - 1].stamp,
        scatter_m: (sum_sq / n).sqrt(),
        mean_marker_error_m: mme,
    }
}

// σ_gt composition

/// The named components of one point's σ_gt, all metres. Serialised into
/// every output point so the composition is auditable per point.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SigmaComponents {
    /// The dwell's positional RMS about its centroid.
    pub scatter_m: f64,
    /// Mean tracker marker residual over the dwell.
    pub mean_marker_error_m: f64,
    /// Tracking component: `√(scatter² + mean_marker_error²)`.
    pub tracking_m: f64,
    /// Pivot component: the artifact's RMS pivot residual.
    pub pivot_m: f64,
    pub penetration_m: f64,
}

/// Composes σ_gt from its named components by sum in quadrature (module
/// docs state the independence model this assumes). Returns the composed
/// σ_gt and the component breakdown.
#[must_use]
pub fn compose_sigma(
    scatter_m: f64,
    mean_marker_error_m: f64,
    pivot_m: f64,
    penetration_m: f64,
) -> (f64, SigmaComponents) {
    let tracking_m = scatter_m.hypot(mean_marker_error_m);
    let sigma_gt_m =
        (tracking_m * tracking_m + pivot_m * pivot_m + penetration_m * penetration_m).sqrt();
    (
        sigma_gt_m,
        SigmaComponents {
            scatter_m,
            mean_marker_error_m,
            tracking_m,
            pivot_m,
            penetration_m,
        },
    )
}

// Stratum assignment and coverage

/// A point's assigned stratum.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stratum {
    /// Inside a named cluster region (checked first, declaration order).
    Cluster(String),
    /// Inside grid cell (`row`, `col`) of the bed grid.
    Grid {
        /// Row index along `y`, `0..rows`.
        row: u32,
        /// Column index along `x`, `0..cols`.
        col: u32,
    },
    /// Matching no planned stratum — reported, never dropped.
    Unplanned,
}

impl Stratum {
    /// The stratum's stable output label: `cluster:<label>`,
    /// `grid:r<row>:c<col>`, or `unplanned`.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Cluster(label) => format!("cluster:{label}"),
            Self::Grid { row, col } => format!("grid:r{row}:c{col}"),
            Self::Unplanned => "unplanned".to_owned(),
        }
    }
}

/// Assigns a point to its stratum by `(x, y)` (module docs for the rule:
/// clusters first in declaration order, then `⌊(v − min)/width⌋` clamped to
/// the last cell — see the module docs on why that is not the same as a
/// half-open interval on a non-dyadic bed — else unplanned).
#[must_use]
pub fn assign_stratum(plan: &PlanConfig, x: f64, y: f64) -> Stratum {
    for cluster in &plan.cluster {
        if in_extent(
            x,
            y,
            cluster.x_min_m,
            cluster.x_max_m,
            cluster.y_min_m,
            cluster.y_max_m,
        ) {
            return Stratum::Cluster(cluster.label.clone());
        }
    }
    let grid = &plan.grid;
    if in_extent(x, y, grid.x_min_m, grid.x_max_m, grid.y_min_m, grid.y_max_m) {
        let col = cell_index(x, grid.x_min_m, grid.x_max_m, grid.cols);
        let row = cell_index(y, grid.y_min_m, grid.y_max_m, grid.rows);
        return Stratum::Grid { row, col };
    }
    Stratum::Unplanned
}

/// Whether `(x, y)` lies in the closed rectangle.
fn in_extent(x: f64, y: f64, x0: f64, x1: f64, y0: f64, y1: f64) -> bool {
    x >= x0 && x <= x1 && y >= y0 && y <= y1
}

/// The cell index of `v` in `count` equal cells over `[min, max]`; the max
/// edge belongs to the last cell. Caller guarantees `min ≤ v ≤ max`.
fn cell_index(v: f64, min: f64, max: f64, count: u32) -> u32 {
    let width = (max - min) / f64::from(count);
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the quotient is clamped to 0..count before the cast"
    )]
    let index = ((v - min) / width).floor().max(0.0) as u32;
    index.min(count - 1)
}

/// One row of the coverage-against-plan report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoverageRow {
    /// The stratum's label (`cluster:<label>` or `grid:r<row>:c<col>`).
    pub stratum: String,
    /// The plan's target count for this stratum.
    pub target: u32,
    /// Points actually captured in this stratum.
    pub captured: u32,
}

/// Coverage against the plan over assigned strata: one row per planned
/// stratum (clusters in declaration order, then grid cells row-major),
/// target vs captured, plus the count of unplanned points — reported, not
/// dropped.
#[must_use]
pub fn coverage(plan: &PlanConfig, assigned: &[Stratum]) -> (Vec<CoverageRow>, u32) {
    let mut rows = Vec::new();
    for cluster in &plan.cluster {
        rows.push(CoverageRow {
            stratum: Stratum::Cluster(cluster.label.clone()).label(),
            target: cluster.target,
            captured: 0,
        });
    }
    for row in 0..plan.grid.rows {
        for col in 0..plan.grid.cols {
            rows.push(CoverageRow {
                stratum: Stratum::Grid { row, col }.label(),
                target: plan.grid.target_per_cell,
                captured: 0,
            });
        }
    }
    let mut unplanned = 0u32;
    for stratum in assigned {
        if *stratum == Stratum::Unplanned {
            unplanned = unplanned.saturating_add(1);
            continue;
        }
        let label = stratum.label();
        if let Some(row) = rows.iter_mut().find(|r| r.stratum == label) {
            row.captured = row.captured.saturating_add(1);
        }
    }
    (rows, unplanned)
}

// Output format

/// The versioned ground-truth output file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroundTruthFile {
    /// The output format version ([`OUTPUT_FORMAT_VERSION`]).
    pub format_version: u32,
    /// Points matching no planned stratum — data, just unplanned.
    pub unplanned_points: u32,
    /// Provenance: tool, inputs, and the σ terms the run used.
    pub header: GroundTruthHeader,
    /// The captured contact points, in capture (time) order.
    pub points: Vec<GtPoint>,
    /// Coverage against the configured plan, one row per planned stratum.
    pub coverage: Vec<CoverageRow>,
}

/// The output header: every identity a reader needs to trace the points.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroundTruthHeader {
    /// The producing tool.
    pub tool: String,
    /// The producing tool's crate version.
    pub tool_version: String,
    /// The wand body id (from the pivot artifact).
    pub body: u32,
    pub penetration_sigma_m: f64,
    /// Identity of the capture session.
    pub session: SessionIdentity,
    /// Identity of the pivot artifact consumed.
    pub pivot_artifact: PivotArtifactIdentity,
    /// The validated capture config, echoed verbatim (identity by content).
    pub config: ConfigEcho,
}

/// The pivot artifact's identity as echoed into the output header: its fit
/// and the hashes of the session it was solved from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PivotArtifactIdentity {
    /// The artifact's fitted tip offset (body frame, metres).
    pub tip_offset_m: [f64; 3],
    /// The artifact's RMS pivot residual, metres (= the pivot σ component).
    pub rms_m: f64,
    /// A consumer judging an accuracy claim against σ_gt should check how close
    /// the fit is to its floor: the closer to the floor, the more of the pivot
    /// contribution [`rms_m`](Self::rms_m) is failing to account for.
    pub rotation_spread: f64,
    /// The artifact's sample count.
    pub sample_count: usize,
    /// The pivot session's config hash.
    pub session_config_hash: String,
    /// The pivot session's calibration hash.
    pub session_calibration_hash: String,
    /// The pivot session's stream hash.
    pub session_stream_hash: String,
}

/// The capture config echoed into the output header. Structurally the
/// validated [`CaptureConfig`]; a separate (de)serialisable mirror so the
/// output file round-trips without making the validated config
/// deserialisable-unvalidated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfigEcho {
    /// `[dwell]` echo.
    pub dwell: DwellEcho,
    /// `[sigma]` echo.
    pub sigma: SigmaEcho,
    /// `[plan]` echo.
    pub plan: PlanEcho,
}

/// `[dwell]` as echoed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DwellEcho {
    /// See [`DwellConfig::radius_m`].
    pub radius_m: f64,
    /// See [`DwellConfig::min_duration_s`].
    pub min_duration_s: f64,
    /// See [`DwellConfig::min_samples`].
    pub min_samples: usize,
    /// See [`DwellConfig::max_gap_s`].
    pub max_gap_s: f64,
}

/// `[sigma]` as echoed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SigmaEcho {
    /// See [`SigmaConfig::penetration_m`].
    pub penetration_m: f64,
}

/// `[plan]` as echoed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanEcho {
    /// See [`PlanConfig::grid`].
    pub grid: GridPlan,
    /// See [`PlanConfig::cluster`].
    #[serde(default)]
    pub cluster: Vec<ClusterPlan>,
}

impl From<&CaptureConfig> for ConfigEcho {
    fn from(config: &CaptureConfig) -> Self {
        Self {
            dwell: DwellEcho {
                radius_m: config.dwell.radius_m,
                min_duration_s: config.dwell.min_duration_s,
                min_samples: config.dwell.min_samples,
                max_gap_s: config.dwell.max_gap_s,
            },
            sigma: SigmaEcho {
                penetration_m: config.sigma.penetration_m,
            },
            plan: PlanEcho {
                grid: config.plan.grid,
                cluster: config.plan.cluster.clone(),
            },
        }
    }
}

/// One ground-truth contact point. `sigma_gt_m` is non-optional: this
/// schema cannot express a point without its uncertainty.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GtPoint {
    /// Contact position in the mocap/world frame, metres.
    pub position_m: [f64; 3],
    /// The composed ground-truth σ, metres.
    pub sigma_gt_m: f64,
    /// The assigned stratum label (`cluster:<l>`, `grid:r<r>:c<c>`,
    /// `unplanned`).
    pub stratum: String,
    /// First dwell sample instant, nanoseconds on the session timeline.
    pub t_start_ns: i64,
    /// Last dwell sample instant, nanoseconds on the session timeline.
    pub t_end_ns: i64,
    /// The named component breakdown behind `sigma_gt_m`.
    pub sigma: SigmaComponents,
    /// Dwell statistics behind this point.
    pub dwell: DwellStats,
}

/// The dwell statistics carried by every output point.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DwellStats {
    /// Number of samples in the dwell.
    pub samples: usize,
    /// Dwell duration `t_end − t_start`, seconds.
    pub duration_s: f64,
    /// RMS distance of the dwell samples from the centroid, metres.
    pub scatter_m: f64,
}

// The capture run

/// Builds the ground-truth file from an opened session, a verified
/// artifact and a validated config — the pure composition the CLI runs and
/// tests attack directly (no I/O, no clock, no RNG).
///
/// # Errors
///
/// Everything [`tip_trajectory`] refuses.
pub fn capture_ground_truth(
    replayer: &SessionReplayer,
    artifact: &PivotArtifact,
    config: &CaptureConfig,
) -> Result<GroundTruthFile, CaptureError> {
    let body = BodyId::new(artifact.fit.body);
    let tips = tip_trajectory(replayer, body, artifact.fit.tip_offset_m)?;
    let dwells = detect_dwells(&tips, &config.dwell);

    let mut points = Vec::with_capacity(dwells.len());
    let mut assigned = Vec::with_capacity(dwells.len());
    for dwell in &dwells {
        let (sigma_gt_m, sigma) = compose_sigma(
            dwell.scatter_m,
            dwell.mean_marker_error_m,
            artifact.fit.rms_m,
            config.sigma.penetration_m,
        );
        let stratum = assign_stratum(&config.plan, dwell.centroid_m[0], dwell.centroid_m[1]);
        let duration_s = dwell
            .t_end
            .checked_duration_since(dwell.t_start)
            .map_or(f64::INFINITY, auga_core::Duration::as_secs_f64);
        points.push(GtPoint {
            position_m: dwell.centroid_m,
            sigma_gt_m,
            sigma,
            stratum: stratum.label(),
            dwell: DwellStats {
                samples: dwell.samples,
                duration_s,
                scatter_m: dwell.scatter_m,
            },
            t_start_ns: dwell.t_start.as_nanos(),
            t_end_ns: dwell.t_end.as_nanos(),
        });
        assigned.push(stratum);
    }
    let (coverage_rows, unplanned_points) = coverage(&config.plan, &assigned);

    Ok(GroundTruthFile {
        format_version: OUTPUT_FORMAT_VERSION,
        header: GroundTruthHeader {
            tool: "auga capture ground-truth".to_owned(),
            tool_version: env!("CARGO_PKG_VERSION").to_owned(),
            body: artifact.fit.body,
            penetration_sigma_m: config.sigma.penetration_m,
            session: SessionIdentity::of(replayer)?,
            pivot_artifact: PivotArtifactIdentity {
                tip_offset_m: artifact.fit.tip_offset_m,
                rms_m: artifact.fit.rms_m,
                rotation_spread: artifact.fit.rotation_spread,
                sample_count: artifact.fit.sample_count,
                session_config_hash: artifact.session.config_hash.clone(),
                session_calibration_hash: artifact.session.calibration_hash.clone(),
                session_stream_hash: artifact.session.stream_hash.clone(),
            },
            config: ConfigEcho::from(config),
        },
        points,
        coverage: coverage_rows,
        unplanned_points,
    })
}

/// The `auga capture ground-truth` entry point: loads the three inputs,
/// captures, writes the output file, and prints the coverage summary.
///
/// The config is validated first (so a missing penetration σ is refused
/// before any other input is touched), then the artifact (re-verified on
/// load), then the session.
///
/// # Errors
///
/// Every [`CaptureError`], rendered to the `String` that `main` puts on
/// stderr with a nonzero exit.
pub fn run_capture(
    session: &Path,
    artifact_path: &Path,
    config_path: &Path,
    output: &Path,
    out: &mut dyn Write,
) -> Result<(), String> {
    let config = CaptureConfig::load(config_path).map_err(|e| e.to_string())?;
    let artifact = PivotArtifact::load(artifact_path)
        .map_err(CaptureError::from)
        .map_err(|e| e.to_string())?;
    let bytes = std::fs::read(session).map_err(|e| {
        CaptureError::SessionRead {
            path: session.display().to_string(),
            message: e.to_string(),
        }
        .to_string()
    })?;
    let replayer = SessionReplayer::open(&bytes).map_err(|e| {
        CaptureError::SessionFormat {
            path: session.display().to_string(),
            message: e.to_string(),
        }
        .to_string()
    })?;

    let file = capture_ground_truth(&replayer, &artifact, &config).map_err(|e| e.to_string())?;
    let toml_text = toml::to_string(&file).map_err(|e| {
        CaptureError::OutputWrite {
            path: output.display().to_string(),
            message: e.to_string(),
        }
        .to_string()
    })?;
    std::fs::write(output, &toml_text).map_err(|e| {
        CaptureError::OutputWrite {
            path: output.display().to_string(),
            message: e.to_string(),
        }
        .to_string()
    })?;

    render_summary(&file, output, out).map_err(|e| e.to_string())
}

/// Prints the human summary of a capture to `out`.
fn render_summary(
    file: &GroundTruthFile,
    output: &Path,
    out: &mut dyn Write,
) -> std::io::Result<()> {
    writeln!(
        out,
        "ground-truth capture: {} contact point(s)",
        file.points.len()
    )?;
    writeln!(out, "  body:                {}", file.header.body)?;
    writeln!(
        out,
        "  penetration sigma:   {:.4} mm (config-sourced)",
        file.header.penetration_sigma_m * 1e3
    )?;
    writeln!(out, "  output:              {}", output.display())?;
    writeln!(out, "  coverage vs plan:")?;
    for row in &file.coverage {
        writeln!(
            out,
            "    {:<24} {:>4} / {:>4}",
            row.stratum, row.captured, row.target
        )?;
    }
    writeln!(out, "  unplanned points:    {}", file.unplanned_points)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "tests may panic on a failed contract")]

    use auga_core::config::ConfigHash;
    use auga_core::{Body, Observation, Pose, Recorder, Rotation, SourceId, World};
    use auga_io::session::{SessionHeader, SessionRecorder};

    use crate::pivot_artifact::{ARTIFACT_FORMAT_VERSION, ArtifactFit};

    use super::*;

    /// A tip sample at `ms` milliseconds with position `p` and marker
    /// residual `mme`.
    fn sample(ms: i64, p: [f64; 3], mme: f64) -> TipSample {
        TipSample {
            stamp: Timestamp::from_nanos(ms * 1_000_000),
            position_m: p,
            mean_marker_error: mme,
        }
    }

    /// The dwell config most tests share: 5 mm radius, 0.5 s minimum,
    /// 5 samples minimum, 50 ms maximum intra-dwell gap.
    fn dwell_config() -> DwellConfig {
        DwellConfig {
            radius_m: 0.005,
            min_duration_s: 0.5,
            min_samples: 5,
            max_gap_s: 0.05,
        }
    }

    /// `n` samples at 100 Hz around `centre` starting at `start_ms`, with a
    /// deterministic ±1 mm jitter cycle (well inside the 5 mm radius).
    fn dwell_samples(start_ms: i64, centre: [f64; 3], n: usize) -> Vec<TipSample> {
        let jitter = [
            [0.001, 0.0, 0.0],
            [0.0, 0.001, 0.0],
            [-0.001, 0.0, 0.0],
            [0.0, -0.001, 0.0],
        ];
        (0..n)
            .map(|i| {
                let j = jitter[i % jitter.len()];
                sample(
                    start_ms + 10 * i as i64,
                    [centre[0] + j[0], centre[1] + j[1], centre[2] + j[2]],
                    1.0e-4,
                )
            })
            .collect()
    }

    /// `n` motion samples at 100 Hz departing `from`, stepping 5 cm per
    /// sample (each step is far beyond the 5 mm dwell radius; the first
    /// sample is already 5 cm away, so no motion sample is ever inside the
    /// preceding dwell's radius).
    fn motion_samples(start_ms: i64, from: [f64; 3], n: usize) -> Vec<TipSample> {
        (0..n)
            .map(|i| {
                sample(
                    start_ms + 10 * i as i64,
                    [from[0] + 0.05 * (i as f64 + 1.0), from[1], from[2]],
                    1.0e-4,
                )
            })
            .collect()
    }

    // -- dwell detection ---------------------------------------------------

    /// Two dwells separated by motion → exactly two points, at the dwell
    /// centres, with dwell statistics matching construction.
    #[test]
    fn two_dwells_separated_by_motion_are_two_points() {
        let a = [1.0, 1.0, 0.0];
        let b = [2.0, 1.5, 0.0];
        let mut samples = dwell_samples(0, a, 60);
        samples.extend(motion_samples(600, [1.0, 1.0, 0.0], 30));
        samples.extend(dwell_samples(900, b, 60));

        let dwells = detect_dwells(&samples, &dwell_config());
        assert_eq!(dwells.len(), 2, "{dwells:?}");
        for (dwell, centre) in dwells.iter().zip([a, b]) {
            // The ±1 mm jitter cycle averages out over 60 samples (15 full
            // cycles), so the centroid is the constructed centre exactly up
            // to floating-point summation error.
            for (got, want) in dwell.centroid_m.iter().zip(centre) {
                assert!((got - want).abs() < 1e-12, "{dwell:?}");
            }
            assert_eq!(dwell.samples, 60);
            // Jitter magnitude is exactly 1 mm on every sample, so the RMS
            // scatter about the centroid is exactly 1 mm.
            assert!((dwell.scatter_m - 0.001).abs() < 1e-12, "{dwell:?}");
            assert!((dwell.mean_marker_error_m - 1.0e-4).abs() < 1e-15);
        }
        // Timestamp spans match construction: 60 samples at 100 Hz.
        assert_eq!(dwells[0].t_start.as_nanos(), 0);
        assert_eq!(dwells[0].t_end.as_nanos(), 590 * 1_000_000);
        assert_eq!(dwells[1].t_start.as_nanos(), 900 * 1_000_000);
        assert_eq!(dwells[1].t_end.as_nanos(), 1490 * 1_000_000);
    }

    /// An occlusion gap longer than the configured bound always splits: two
    /// halves that each pass the gates become two points at the same
    /// location…
    #[test]
    fn occlusion_gap_splits_a_dwell_into_two_points() {
        let c = [1.0, 1.0, 0.0];
        let mut samples = dwell_samples(0, c, 60); // 0..590 ms
        samples.extend(dwell_samples(800, c, 60)); // 210 ms gap > 50 ms
        let dwells = detect_dwells(&samples, &dwell_config());
        assert_eq!(dwells.len(), 2, "{dwells:?}");
        assert_eq!(dwells[0].samples, 60);
        assert_eq!(dwells[1].samples, 60);

        // Control: the same 120 samples without the gap are one dwell.
        let mut contiguous = dwell_samples(0, c, 60);
        contiguous.extend(dwell_samples(600, c, 60));
        let merged = detect_dwells(&contiguous, &dwell_config());
        assert_eq!(merged.len(), 1, "{merged:?}");
        assert_eq!(merged[0].samples, 120);
    }

    /// …and two halves that each fail the duration gate emit **nothing**,
    /// even though the bridged window would have passed — the gap is never
    /// silently bridged.
    #[test]
    fn occlusion_gap_is_never_bridged_into_an_accepted_dwell() {
        let c = [1.0, 1.0, 0.0];
        let mut samples = dwell_samples(0, c, 30); // 0..290 ms < 500 ms
        samples.extend(dwell_samples(500, c, 30)); // 210 ms gap; 500..790 ms
        // Bridged, the window would span 790 ms ≥ 500 ms — the gap must
        // prevent exactly that.
        assert_eq!(detect_dwells(&samples, &dwell_config()), vec![]);
    }

    /// A sub-duration touch emits nothing.
    #[test]
    fn sub_duration_touch_emits_nothing() {
        let samples = dwell_samples(0, [1.0, 1.0, 0.0], 20); // 190 ms
        assert_eq!(detect_dwells(&samples, &dwell_config()), vec![]);
    }

    /// **The radius is measured from the anchor, not from the previous
    /// sample.** A drift whose every consecutive step is well inside the
    /// radius, but which crosses the radius faster than `min_duration_s`,
    /// is *not* a dwell: the tip is moving, and a chain-to-previous rule
    /// would emit a contact point at a position the tip never stopped at.
    ///
    /// "Crosses the radius faster than `min_duration_s`" is the whole of it,
    /// and this fixture is **not** the slow case despite its name: at 1 mm
    /// per sample it leaves a 5 mm radius within six samples, 50 ms against
    /// a 500 ms minimum. A drift that leaves the radius *slowly enough* is
    /// not rejected — it is chopped into a row of published points, which is
    /// the sweep case under the resolution limit in the [module docs](self).
    /// Rejection here and multiplication there are two sides of one rule,
    /// and no single speed separates them: the module docs give a circle
    /// that is never rejected at any speed.
    ///
    /// Construction: 60 samples at 100 Hz drifting 1 mm each (step 1 mm ≪
    /// 5 mm radius; total 59 mm ≫ radius). Under the anchor rule the window
    /// closes after ~6 samples (50 ms ≪ the 500 ms minimum), so nothing is
    /// emitted; under a chain rule all 60 would form one 590 ms "dwell".
    #[test]
    fn a_slow_drift_is_not_a_dwell() {
        let drift: Vec<TipSample> = (0..60)
            .map(|i| sample(10 * i, [1.0 + 0.001 * i as f64, 1.0, 0.0], 1.0e-4))
            .collect();
        // Every consecutive step is inside the radius…
        for pair in drift.windows(2) {
            assert!(distance(pair[0].position_m, pair[1].position_m) < dwell_config().radius_m);
        }
        // …and the total excursion is far outside it.
        assert!(
            distance(drift[0].position_m, drift[59].position_m) > 10.0 * dwell_config().radius_m
        );
        assert_eq!(detect_dwells(&drift, &dwell_config()), vec![]);
    }

    /// A window long enough in duration but below the sample minimum emits
    /// nothing (sparse samples under a generous gap bound).
    #[test]
    fn below_minimum_sample_count_emits_nothing() {
        let config = DwellConfig {
            max_gap_s: 0.5,
            ..dwell_config()
        };
        // 3 samples over 0.6 s: duration passes, count 3 < 5 fails.
        let samples = vec![
            sample(0, [1.0, 1.0, 0.0], 1e-4),
            sample(300, [1.0, 1.0, 0.0], 1e-4),
            sample(600, [1.0, 1.0, 0.0], 1e-4),
        ];
        assert_eq!(detect_dwells(&samples, &config), vec![]);
    }

    /// Dwell statistics are exact on a constructed window: centroid,
    /// scatter, marker-error mean, span.
    #[test]
    fn dwell_statistics_match_construction_exactly() {
        let config = DwellConfig {
            radius_m: 0.005,
            min_duration_s: 0.5,
            min_samples: 4,
            max_gap_s: 0.25,
        };
        let c = [2.0, 3.0, 0.5];
        let d = 0.001;
        let samples = vec![
            sample(0, [c[0] + d, c[1], c[2]], 1.0e-4),
            sample(200, [c[0], c[1] + d, c[2]], 2.0e-4),
            sample(400, [c[0] - d, c[1], c[2]], 3.0e-4),
            sample(600, [c[0], c[1] - d, c[2]], 4.0e-4),
        ];
        let dwells = detect_dwells(&samples, &config);
        assert_eq!(dwells.len(), 1, "{dwells:?}");
        let dwell = &dwells[0];
        for (got, want) in dwell.centroid_m.iter().zip(c) {
            assert!((got - want).abs() < 1e-12);
        }
        // Every sample sits exactly `d` from the centroid → RMS = d.
        assert!((dwell.scatter_m - d).abs() < 1e-12, "{dwell:?}");
        assert!((dwell.mean_marker_error_m - 2.5e-4).abs() < 1e-15);
        assert_eq!(dwell.samples, 4);
        assert_eq!(dwell.t_start.as_nanos(), 0);
        assert_eq!(dwell.t_end.as_nanos(), 600 * 1_000_000);
    }

    // -- σ composition -----------------------------------------------------

    /// The quadrature composition reproduces by hand on a 3-4-5 case, and
    /// the components are carried through named.
    #[test]
    fn sigma_composition_reproduces_by_hand() {
        let (sigma_gt, parts) = compose_sigma(3.0e-3, 4.0e-3, 2.0e-3, 4.0e-3);
        // tracking = √(3² + 4²) mm = 5 mm exactly.
        assert!((parts.tracking_m - 5.0e-3).abs() < 1e-18, "{parts:?}");
        // σ_gt = √(5² + 2² + 4²) mm = √45 mm.
        let expected = 45.0_f64.sqrt() * 1e-3;
        assert!((sigma_gt - expected).abs() < 1e-18, "{sigma_gt}");
        assert_eq!(parts.scatter_m, 3.0e-3);
        assert_eq!(parts.mean_marker_error_m, 4.0e-3);
        assert_eq!(parts.pivot_m, 2.0e-3);
        assert_eq!(parts.penetration_m, 4.0e-3);
    }

    /// σ_gt is strictly positive whenever the penetration term is (the
    /// config requires it positive), even for a zero-scatter dwell.
    #[test]
    fn sigma_is_positive_for_a_perfect_dwell() {
        let (sigma_gt, _) = compose_sigma(0.0, 0.0, 0.0, 1.0e-3);
        assert!((sigma_gt - 1.0e-3).abs() < 1e-18);
    }

    // -- config ------------------------------------------------------------

    /// A complete valid config for the parse tests.
    fn config_toml(sigma_section: &str) -> String {
        format!(
            r#"
[dwell]
radius_m = 0.005
min_duration_s = 0.5
min_samples = 5
max_gap_s = 0.05

{sigma_section}

[plan.grid]
x_min_m = 0.0
x_max_m = 2.0
y_min_m = 0.0
y_max_m = 2.0
rows = 2
cols = 2
target_per_cell = 10

[[plan.cluster]]
label = "crater_rim"
x_min_m = 0.5
x_max_m = 1.0
y_min_m = 0.5
y_max_m = 1.0
target = 20
"#
        )
    }

    /// A valid config parses, with every field carried through.
    #[test]
    fn valid_config_parses_and_validates() {
        let config = CaptureConfig::parse(
            &config_toml("[sigma]\npenetration_m = 0.003"),
            Path::new("capture.toml"),
        )
        .unwrap();
        assert_eq!(config.dwell.radius_m, 0.005);
        assert_eq!(config.dwell.min_samples, 5);
        assert_eq!(config.sigma.penetration_m, 0.003);
        assert_eq!(config.plan.grid.rows, 2);
        assert_eq!(config.plan.cluster.len(), 1);
        assert_eq!(config.plan.cluster[0].label, "crater_rim");
    }

    #[test]
    fn missing_penetration_sigma_refuses_by_name() {
        for sigma_section in ["", "[sigma]"] {
            let err = CaptureConfig::parse(&config_toml(sigma_section), Path::new("capture.toml"))
                .unwrap_err();
            assert_eq!(err, CaptureError::PenetrationSigmaMissing);
            let message = err.to_string();
            assert!(message.contains("penetration"), "{message}");
            assert!(message.contains("never invents"), "{message}");
        }
    }

    #[test]
    fn non_positive_penetration_sigma_is_refused() {
        for value in ["0.0", "-0.001", "nan", "inf"] {
            let err = CaptureConfig::parse(
                &config_toml(&format!("[sigma]\npenetration_m = {value}")),
                Path::new("capture.toml"),
            )
            .unwrap_err();
            let message = err.to_string();
            assert!(
                matches!(err, CaptureError::PenetrationSigmaNotPositive { .. }),
                "{value}: {err:?}"
            );
            assert!(message.contains("penetration"), "{message}");
        }
    }

    /// A typo'd σ key is a parse error, not a silently-missing term.
    #[test]
    fn unknown_config_key_is_refused_not_ignored() {
        let err = CaptureConfig::parse(
            &config_toml("[sigma]\npenetraton_m = 0.003"),
            Path::new("capture.toml"),
        )
        .unwrap_err();
        assert!(matches!(err, CaptureError::ConfigParse { .. }), "{err:?}");
    }

    /// Dwell bounds are validated with the offending field named.
    #[test]
    fn non_positive_dwell_parameters_are_refused_by_field() {
        let text = config_toml("[sigma]\npenetration_m = 0.003")
            .replace("radius_m = 0.005", "radius_m = 0.0");
        let err = CaptureConfig::parse(&text, Path::new("capture.toml")).unwrap_err();
        match err {
            CaptureError::ConfigInvalid { field, .. } => {
                assert_eq!(field, "dwell.radius_m");
            }
            other => panic!("expected ConfigInvalid, got {other:?}"),
        }
    }

    /// Duplicate cluster labels are refused (coverage rows would be
    /// ambiguous).
    #[test]
    fn duplicate_cluster_labels_are_refused() {
        let mut text = config_toml("[sigma]\npenetration_m = 0.003");
        text.push_str(
            "\n[[plan.cluster]]\nlabel = \"crater_rim\"\nx_min_m = 1.5\n\
             x_max_m = 1.8\ny_min_m = 1.5\ny_max_m = 1.8\ntarget = 5\n",
        );
        let err = CaptureConfig::parse(&text, Path::new("capture.toml")).unwrap_err();
        match err {
            CaptureError::ConfigInvalid { field, reason, .. } => {
                assert_eq!(field, "plan.cluster.label");
                assert!(reason.contains("crater_rim"), "{reason}");
            }
            other => panic!("expected ConfigInvalid, got {other:?}"),
        }
    }

    // -- stratification ----------------------------------------------------

    /// The 2×2-grid-plus-one-cluster plan of the config fixture.
    fn plan() -> PlanConfig {
        CaptureConfig::parse(
            &config_toml("[sigma]\npenetration_m = 0.003"),
            Path::new("capture.toml"),
        )
        .unwrap()
        .plan
    }

    /// A grid over `0…2 × 0…2` with the given clusters — built directly so
    /// the boundary tests below can use extents the TOML fixture does not
    /// have.
    fn plan_with(cluster: Vec<ClusterPlan>) -> PlanConfig {
        PlanConfig {
            grid: GridPlan {
                x_min_m: 0.0,
                x_max_m: 2.0,
                y_min_m: 0.0,
                y_max_m: 2.0,
                rows: 2,
                cols: 2,
                target_per_cell: 10,
            },
            cluster,
        }
    }

    /// One cluster, named, with an explicit extent.
    fn cluster(label: &str, x: (f64, f64), y: (f64, f64)) -> ClusterPlan {
        ClusterPlan {
            label: label.to_owned(),
            x_min_m: x.0,
            x_max_m: x.1,
            y_min_m: y.0,
            y_max_m: y.1,
            target: 5,
        }
    }

    /// Overlapping clusters resolve in **declaration order** — the module
    /// doc says "in declaration order" and nothing else pins it. A point
    /// inside both goes to the first declared, whichever way the pair is
    /// written.
    #[test]
    fn overlapping_clusters_resolve_in_declaration_order() {
        let a = cluster("first", (0.0, 1.0), (0.0, 1.0));
        let b = cluster("second", (0.5, 1.5), (0.5, 1.5));
        // (0.75, 0.75) is inside both extents.
        assert!(0.75 >= a.x_min_m && 0.75 <= a.x_max_m);
        assert!(0.75 >= b.x_min_m && 0.75 <= b.x_max_m);

        let forward = plan_with(vec![a.clone(), b.clone()]);
        assert_eq!(
            assign_stratum(&forward, 0.75, 0.75),
            Stratum::Cluster("first".to_owned())
        );
        // Reversing the declaration reverses the winner — so the rule is
        // order, not label ordering or extent size.
        let reversed = plan_with(vec![b, a]);
        assert_eq!(
            assign_stratum(&reversed, 0.75, 0.75),
            Stratum::Cluster("second".to_owned())
        );
    }

    /// A cluster extent is tested against `(x, y)` in that order. Every
    /// other cluster fixture here is square, which cannot tell an x/y swap
    /// from the truth; this one is deliberately asymmetric.
    #[test]
    fn cluster_extent_is_not_axis_symmetric() {
        // x ∈ 0.2…0.4, y ∈ 1.2…1.8 — disjoint intervals, so a swap moves
        // every point out of the extent.
        let plan = plan_with(vec![cluster("rim", (0.2, 0.4), (1.2, 1.8))]);
        assert_eq!(
            assign_stratum(&plan, 0.3, 1.5),
            Stratum::Cluster("rim".to_owned())
        );
        // The transposed point is *not* in the cluster; it falls through to
        // the grid.
        assert_eq!(
            assign_stratum(&plan, 1.5, 0.3),
            Stratum::Grid { row: 0, col: 1 }
        );
    }

    /// The cell index is the **floor** of the scaled offset, not the nearest
    /// cell centre. `x = 0.6` in a 2-column grid over `0…2` is column 0
    /// under `floor` and column 1 under `round`; the other interior fixtures
    /// (0.25, 1.5) agree under both and so cannot tell them apart.
    ///
    /// This fixture's bed is `0…2` with 2 columns, so its origin is 0 and
    /// its width is exactly 1 and every comparison here is exact. That is
    /// what it pins and all it pins: shift the same-width, same-column bed
    /// to `0.4…2.4` and the interior boundary lands in the *lower* cell
    /// (module docs). Nothing in this suite exercises a non-zero origin,
    /// a translated-bed case is needed to pin non-zero-origin boundaries.
    #[test]
    fn grid_cell_index_floors_rather_than_rounds() {
        let plan = plan_with(Vec::new());
        assert_eq!(
            assign_stratum(&plan, 0.6, 0.25),
            Stratum::Grid { row: 0, col: 0 }
        );
        // Same discrimination on the row axis.
        assert_eq!(
            assign_stratum(&plan, 0.25, 0.6),
            Stratum::Grid { row: 0, col: 0 }
        );
        // …and the cell above the midpoint is still reached.
        assert_eq!(
            assign_stratum(&plan, 1.4, 1.4),
            Stratum::Grid { row: 1, col: 1 }
        );
    }

    /// A sample at exactly the radius belongs to the dwell and one ULP
    /// beyond it does not — **for this fixture's coordinates only.**
    ///
    /// The fixture anchors at the origin and uses the config's own
    /// `radius_m` as the coordinate, so the distance `distance` computes is
    /// bit-equal to the threshold and the equality case is exact by
    /// construction. It therefore pins the **operator** (`>` rather than
    /// `>=`), not the inclusivity of the boundary for arbitrary positions:
    /// `distance` is `sqrt(fma(dx,dx, fma(dy,dy, dz·dz)))`, which can sit
    /// one ULP either side of the correctly-rounded distance, so a sample
    /// whose exact distance is just inside the radius can be dropped and one
    /// just outside can be kept (module docs). The same caution applies here
    /// as to the gap-boundary test below: a test that derives its threshold
    /// through the arithmetic under test cannot see that arithmetic's own
    /// error.
    #[test]
    fn the_dwell_radius_boundary_is_inclusive() {
        let config = dwell_config();
        // Anchor at the origin, so the distance is the coordinate itself and
        // the comparison is against the very same f64 the config holds.
        let at = |x: f64| -> Vec<TipSample> {
            (0..60)
                .map(|i| sample(10 * i, [if i % 2 == 0 { 0.0 } else { x }, 0.0, 0.0], 1e-4))
                .collect()
        };
        let exact = at(config.radius_m);
        assert_eq!(
            distance(exact[1].position_m, exact[0].position_m),
            config.radius_m,
            "the fixture must sit exactly on the boundary"
        );
        let dwells = detect_dwells(&exact, &config);
        assert_eq!(dwells.len(), 1, "{dwells:?}");
        assert_eq!(dwells[0].samples, 60);

        // One ULP beyond: every candidate collapses to a single sample, so
        // nothing survives the duration gate.
        let beyond = at(f64::from_bits(config.radius_m.to_bits() + 1));
        assert!(distance(beyond[1].position_m, beyond[0].position_m) > config.radius_m);
        assert_eq!(detect_dwells(&beyond, &config), vec![]);
    }

    /// The minimum duration is **inclusive** ("at least"): a window spanning
    /// exactly `min_duration_s` is a dwell, one nanosecond short is not.
    ///
    /// This fixture derives its threshold through `as_secs_f64` like the two
    /// boundary tests either side of it, so on its own it pins the operator
    /// (`>=`) rather than the semantics. Unlike them, the conclusion holds
    /// anyway: `ns as f64 * 1e-9` uses `fl(1e-9) > 1e-9`, and rounding is
    /// monotone, so for any span within `i64` the converted value is at or
    /// above the exact quotient — it cannot land below a threshold literal
    /// converted the same way. A duration of exactly `min_duration_s` is
    /// therefore never rejected, which is the direction that matters here.
    /// The gap comparison has no such protection because its operator points
    /// the other way (module docs).
    #[test]
    fn the_minimum_duration_boundary_is_inclusive() {
        // Take the threshold from the same arithmetic the detector uses, so
        // "exactly" is exact rather than nearly.
        let exact_span = Timestamp::from_nanos(500_000_000)
            .checked_duration_since(Timestamp::ORIGIN)
            .unwrap()
            .as_secs_f64();
        let config = DwellConfig {
            radius_m: 0.005,
            min_duration_s: exact_span,
            min_samples: 5,
            max_gap_s: 0.2,
        };
        let run = |last_ns: i64| -> Vec<TipSample> {
            let mut samples: Vec<TipSample> = (0..5)
                .map(|i| sample(100 * i, [1.0, 1.0, 0.0], 1e-4))
                .collect();
            samples.push(TipSample {
                stamp: Timestamp::from_nanos(last_ns),
                position_m: [1.0, 1.0, 0.0],
                mean_marker_error: 1e-4,
            });
            samples
        };
        let dwells = detect_dwells(&run(500_000_000), &config);
        assert_eq!(dwells.len(), 1, "{dwells:?}");
        assert_eq!(dwells[0].samples, 6);
        // One nanosecond short of the threshold: nothing.
        assert_eq!(detect_dwells(&run(499_999_999), &config), vec![]);
    }

    /// A gap one nanosecond beyond `max_gap_s` splits; a gap of exactly
    /// `max_gap_s` does not — **for this fixture's threshold only.**
    ///
    /// This test derives its threshold by round-tripping 50 ms through the
    /// same `as_secs_f64` the code uses, so its equality case is `x > x` by
    /// construction and holds whatever that conversion does. It therefore
    /// pins the **operator** (`>` rather than `>=`) and not the inclusivity
    /// of the boundary for a threshold written as a decimal in a config
    /// file: at `max_gap_s = 0.3`, for one, an exactly-0.3 s gap *does*
    /// split (module docs). A test that computes its own threshold through
    /// the arithmetic under test cannot see that, which is why this one did
    /// not.
    #[test]
    fn the_maximum_gap_boundary_is_inclusive() {
        let exact_gap = Timestamp::from_nanos(50_000_000)
            .checked_duration_since(Timestamp::ORIGIN)
            .unwrap()
            .as_secs_f64();
        let config = DwellConfig {
            radius_m: 0.005,
            min_duration_s: 0.25,
            min_samples: 5,
            max_gap_s: exact_gap,
        };
        // Two 30-sample halves at 100 Hz (290 ms each, both over the 250 ms
        // minimum on their own), separated by the gap under test.
        let run = |gap_ns: i64| -> Vec<TipSample> {
            let mut samples: Vec<TipSample> = (0..30)
                .map(|i| sample(10 * i, [1.0, 1.0, 0.0], 1e-4))
                .collect();
            let resume = 290_000_000 + gap_ns;
            samples.extend((0..30).map(|i| TipSample {
                stamp: Timestamp::from_nanos(resume + 10_000_000 * i),
                position_m: [1.0, 1.0, 0.0],
                mean_marker_error: 1e-4,
            }));
            samples
        };
        // Exactly the bound: one dwell spanning both halves.
        let joined = detect_dwells(&run(50_000_000), &config);
        assert_eq!(joined.len(), 1, "{joined:?}");
        assert_eq!(joined[0].samples, 60);
        // One nanosecond more: two dwells, each half on its own.
        let split = detect_dwells(&run(50_000_001), &config);
        assert_eq!(split.len(), 2, "{split:?}");
        assert_eq!(split[0].samples, 30);
        assert_eq!(split[1].samples, 30);
    }

    /// Stratum assignment on a **dyadic** bed, where the cell arithmetic is
    /// exact: clusters first, interior boundaries in the upper cell, bed max
    /// edges closed, outside → unplanned.
    #[test]
    fn stratum_assignment_covers_grid_cluster_edges_and_unplanned() {
        let plan = plan();
        // Grid cells (cols index x, rows index y; cells are [min, next)).
        assert_eq!(
            assign_stratum(&plan, 0.25, 0.25),
            Stratum::Grid { row: 0, col: 0 }
        );
        assert_eq!(
            assign_stratum(&plan, 1.5, 0.25),
            Stratum::Grid { row: 0, col: 1 }
        );
        assert_eq!(
            assign_stratum(&plan, 0.25, 1.5),
            Stratum::Grid { row: 1, col: 0 }
        );
        // Interior edge x = 1.0 belongs to the upper cell (half-open).
        assert_eq!(
            assign_stratum(&plan, 1.0, 0.0),
            Stratum::Grid { row: 0, col: 1 }
        );
        // The bed's max corner belongs to the last cell (closed max edge).
        assert_eq!(
            assign_stratum(&plan, 2.0, 2.0),
            Stratum::Grid { row: 1, col: 1 }
        );
        // Inside the cluster: the cluster wins over the grid cell under it.
        assert_eq!(
            assign_stratum(&plan, 0.75, 0.75),
            Stratum::Cluster("crater_rim".to_owned())
        );
        // Cluster edges are closed.
        assert_eq!(
            assign_stratum(&plan, 0.5, 0.5),
            Stratum::Cluster("crater_rim".to_owned())
        );
        // Off the bed entirely: unplanned, not dropped and not an error.
        assert_eq!(assign_stratum(&plan, 3.0, 1.0), Stratum::Unplanned);
        assert_eq!(assign_stratum(&plan, -0.1, 0.5), Stratum::Unplanned);
    }

    /// Coverage against the plan is exact: per-stratum target vs captured,
    /// unplanned counted separately, empty strata still reported.
    #[test]
    fn coverage_report_is_exact_and_reports_unplanned() {
        let plan = plan();
        let assigned = vec![
            Stratum::Grid { row: 0, col: 0 },
            Stratum::Grid { row: 0, col: 0 },
            Stratum::Grid { row: 1, col: 1 },
            Stratum::Cluster("crater_rim".to_owned()),
            Stratum::Unplanned,
        ];
        let (rows, unplanned) = coverage(&plan, &assigned);
        // 1 cluster + 4 grid cells, cluster first, grid row-major.
        assert_eq!(rows.len(), 5);
        assert_eq!(
            rows[0],
            CoverageRow {
                stratum: "cluster:crater_rim".to_owned(),
                target: 20,
                captured: 1
            }
        );
        assert_eq!(
            rows[1],
            CoverageRow {
                stratum: "grid:r0:c0".to_owned(),
                target: 10,
                captured: 2
            }
        );
        assert_eq!(
            rows[2],
            CoverageRow {
                stratum: "grid:r0:c1".to_owned(),
                target: 10,
                captured: 0
            }
        );
        assert_eq!(
            rows[3],
            CoverageRow {
                stratum: "grid:r1:c0".to_owned(),
                target: 10,
                captured: 0
            }
        );
        assert_eq!(
            rows[4],
            CoverageRow {
                stratum: "grid:r1:c1".to_owned(),
                target: 10,
                captured: 1
            }
        );
        assert_eq!(unplanned, 1);
    }

    // -- tip trajectory ----------------------------------------------------

    /// Records one wand pose sample per entry through the real recorder.
    fn session_bytes(poses: &[(i64, Pose<Body, World>, f64)], wand: u32) -> Vec<u8> {
        let header = SessionHeader::new(ConfigHash::from_bytes([0; 32]), String::new());
        let mut recorder = SessionRecorder::new(header).unwrap();
        for (i, (ms, pose, mme)) in poses.iter().enumerate() {
            let stamp = Timestamp::from_nanos(ms * 1_000_000);
            recorder
                .record(&SessionEvent::Observation(Observation {
                    source: SourceId::new(1),
                    seq: i as u64,
                    stamp,
                    payload: Payload::Poses(vec![auga_core::RigidBodySample {
                        body: BodyId::new(wand),
                        stamp,
                        pose: *pose,
                        mean_marker_error: *mme,
                    }]),
                }))
                .unwrap();
        }
        recorder.finish().unwrap()
    }

    /// Tip positions are `R·p + t` to numerical precision — checked against
    /// an analytically known case and against an independent rotation of
    /// the offset.
    #[test]
    fn tip_trajectory_is_r_p_plus_t_exactly() {
        let p = [0.1, -0.05, 0.21];
        // Analytic case: 90° about +z maps p to (0.05, 0.1, 0.21).
        let quarter =
            Rotation::from_axis_angle([0.0, 0.0, 1.0], core::f64::consts::FRAC_PI_2).unwrap();
        let poses = vec![
            (
                0i64,
                Pose::<Body, World>::from_parts(BodyId::new(7), (), [10.0, 20.0, 30.0], quarter),
                1e-4,
            ),
            (
                10i64,
                Pose::<Body, World>::from_parts(
                    BodyId::new(7),
                    (),
                    [1.0, 2.0, 3.0],
                    Rotation::from_axis_angle([0.577, 0.577, 0.578], 1.1).unwrap(),
                ),
                2e-4,
            ),
        ];
        let bytes = session_bytes(&poses, 7);
        let replayer = SessionReplayer::open(&bytes).unwrap();
        let tips = tip_trajectory(&replayer, BodyId::new(7), p).unwrap();
        assert_eq!(tips.len(), 2);

        let analytic = [10.0 + 0.05, 20.0 + 0.1, 30.0 + 0.21];
        for (got, want) in tips[0].position_m.iter().zip(analytic) {
            assert!((got - want).abs() < 1e-12, "{tips:?}");
        }
        // Independent check via rotate_vector + translation.
        for (tip, (_, pose, mme)) in tips.iter().zip(&poses) {
            let rp = pose.rotation().rotate_vector(p);
            let t = pose.translation();
            for axis in 0..3 {
                assert!((tip.position_m[axis] - (rp[axis] + t[axis])).abs() < 1e-12);
            }
            assert_eq!(tip.mean_marker_error, *mme);
        }
        assert_eq!(tips[0].stamp.as_nanos(), 0);
        assert_eq!(tips[1].stamp.as_nanos(), 10_000_000);
    }

    /// An absent wand body names the bodies that do exist.
    #[test]
    fn absent_body_is_an_error_naming_present_bodies() {
        let pose = Pose::<Body, World>::from_parts(
            BodyId::new(7),
            (),
            [0.0, 0.0, 0.0],
            Rotation::identity(),
        );
        let bytes = session_bytes(&[(0, pose, 1e-4)], 7);
        let replayer = SessionReplayer::open(&bytes).unwrap();
        let err = tip_trajectory(&replayer, BodyId::new(3), [0.0; 3]).unwrap_err();
        assert_eq!(
            err,
            CaptureError::BodyNotFound {
                body: 3,
                seen: "7".to_owned()
            }
        );
    }

    // -- end to end over a real session ------------------------------------

    /// A pivot artifact constructed directly (fields are honest: an
    /// accepted-fit-shaped artifact for the capture tests).
    fn artifact(body: u32, tip_offset_m: [f64; 3], rms_m: f64) -> PivotArtifact {
        PivotArtifact {
            format_version: ARTIFACT_FORMAT_VERSION,
            fit: ArtifactFit {
                body,
                tip_offset_m,
                pivot_world_m: [0.0; 3],
                rms_m,
                rotation_spread: 0.5,
                sample_count: 60,
            },
            session: crate::pivot_artifact::SessionIdentity {
                config_hash: "00".repeat(32),
                calibration_hash: "11".repeat(32),
                stream_hash: "22".repeat(32),
            },
        }
    }

    /// Full chain over a recorded session: dwells → points with composed
    /// σ_gt, strata assigned, coverage exact, header identities carried.
    #[test]
    fn capture_over_a_recorded_session_composes_points_and_coverage() {
        let wand = 3;
        let p = [0.1, 0.0, 0.2];
        // Identity rotations: tip = p + t, so t = target − p.
        let place = |target: [f64; 3]| [target[0] - p[0], target[1] - p[1], target[2] - p[2]];
        // Dwell 1 inside the cluster; dwell 2 in grid r1c1; plus motion and
        // one dwell far off the bed (unplanned).
        let mut poses = Vec::new();
        let push_dwell = |poses: &mut Vec<(i64, Pose<Body, World>, f64)>,
                          start_ms: i64,
                          target: [f64; 3]| {
            for i in 0..60i64 {
                poses.push((
                    start_ms + 10 * i,
                    Pose::from_parts(BodyId::new(wand), (), place(target), Rotation::identity()),
                    2.0e-4,
                ));
            }
        };
        push_dwell(&mut poses, 0, [0.75, 0.75, 0.1]);
        for i in 0..20i64 {
            poses.push((
                600 + 10 * i,
                Pose::from_parts(
                    BodyId::new(wand),
                    (),
                    place([0.75 + 0.05 * (i as f64 + 1.0), 0.75, 0.1]),
                    Rotation::identity(),
                ),
                2.0e-4,
            ));
        }
        push_dwell(&mut poses, 900, [1.5, 1.5, 0.05]);
        push_dwell(&mut poses, 1800, [5.0, 5.0, 0.0]);

        let bytes = session_bytes(&poses, wand);
        let replayer = SessionReplayer::open(&bytes).unwrap();
        let artifact = artifact(wand, p, 2.0e-4);
        let config = CaptureConfig::parse(
            &config_toml("[sigma]\npenetration_m = 0.003"),
            Path::new("capture.toml"),
        )
        .unwrap();

        let file = capture_ground_truth(&replayer, &artifact, &config).unwrap();
        assert_eq!(file.format_version, OUTPUT_FORMAT_VERSION);
        assert_eq!(file.points.len(), 3);
        assert_eq!(file.unplanned_points, 1);

        let expected = [
            ([0.75, 0.75, 0.1], "cluster:crater_rim"),
            ([1.5, 1.5, 0.05], "grid:r1:c1"),
            ([5.0, 5.0, 0.0], "unplanned"),
        ];
        for (point, (position, stratum)) in file.points.iter().zip(expected) {
            for (got, want) in point.position_m.iter().zip(position) {
                assert!((got - want).abs() < 1e-12, "{point:?}");
            }
            assert_eq!(point.stratum, stratum);
            // Zero-scatter dwells: σ_gt = √(mme² + pivot² + penetration²)
            // exactly, reproduced by hand.
            let by_hand = (2.0e-4_f64 * 2.0e-4 + 2.0e-4 * 2.0e-4 + 0.003 * 0.003).sqrt();
            assert!((point.sigma_gt_m - by_hand).abs() < 1e-15, "{point:?}");
            assert!(point.sigma.scatter_m < 1e-12);
            assert_eq!(point.sigma.penetration_m, 0.003);
            assert_eq!(point.sigma.pivot_m, 2.0e-4);
            assert_eq!(point.dwell.samples, 60);
            assert!((point.dwell.duration_s - 0.59).abs() < 1e-12);
        }

        // Coverage: cluster 1/20, r1c1 1/10, other cells 0/10.
        let row = |label: &str| {
            file.coverage
                .iter()
                .find(|r| r.stratum == label)
                .unwrap()
                .clone()
        };
        assert_eq!(row("cluster:crater_rim").captured, 1);
        assert_eq!(row("grid:r1:c1").captured, 1);
        assert_eq!(row("grid:r0:c0").captured, 0);

        // Header: identities and the σ terms used.
        assert_eq!(file.header.body, wand);
        assert_eq!(file.header.penetration_sigma_m, 0.003);
        assert_eq!(file.header.pivot_artifact.rms_m, 2.0e-4);
        assert_eq!(
            file.header.pivot_artifact.rotation_spread,
            artifact.fit.rotation_spread
        );
        assert_eq!(file.header.pivot_artifact.rotation_spread, 0.5);
        assert_eq!(
            file.header.pivot_artifact.session_stream_hash,
            "22".repeat(32)
        );
        assert_eq!(
            file.header.session.config_hash,
            ConfigHash::from_bytes([0; 32]).to_hex()
        );
        assert_eq!(file.header.config.sigma.penetration_m, 0.003);
        assert_eq!(file.header.config.dwell.radius_m, 0.005);

        // The file round-trips through its own TOML form.
        let text = toml::to_string(&file).unwrap();
        let back: GroundTruthFile = toml::from_str(&text).unwrap();
        assert_eq!(back, file);
    }

    #[test]
    fn point_without_sigma_gt_is_unrepresentable() {
        let with_sigma = r#"
position_m = [1.0, 2.0, 3.0]
sigma_gt_m = 0.0031
stratum = "unplanned"
t_start_ns = 0
t_end_ns = 590000000

[sigma]
scatter_m = 0.001
mean_marker_error_m = 0.0002
tracking_m = 0.00102
pivot_m = 0.0002
penetration_m = 0.003

[dwell]
samples = 60
duration_s = 0.59
scatter_m = 0.001
"#;
        assert!(toml::from_str::<GtPoint>(with_sigma).is_ok());
        let without = with_sigma.replace("sigma_gt_m = 0.0031\n", "");
        let err = toml::from_str::<GtPoint>(&without).unwrap_err();
        assert!(err.to_string().contains("sigma_gt_m"), "{err}");
    }
}
