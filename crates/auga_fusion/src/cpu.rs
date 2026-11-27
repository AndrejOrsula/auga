//! Deterministic CPU reference for fusion, used in GPU
//! comparisons. Observations run in caller order, without clock reads.
//! [`CpuIntegrator::integrate`] is unmasked;
//! [`CpuIntegrator::integrate_masked`] applies a [`HullMask`].
//! CPU weight curves
//! default to identity and are not applied by the GPU backend.
//!
//! # Masked integration
//!
//! Because fusion cannot undo stored values, masking rejects evidence before
//! allocation or scales its weight. A zero factor at a point, depth hit, or
//! ray end rejects that element before marking and increments
//! [`IntegrateStats::excluded_elements`]; if all are rejected, the map hash
//! is unchanged. At voxel centres, the factor scales block-gated weight at
//! `obs.stamp`; a rounded zero skips the voxel and increments
//! [`IntegrateStats::suppressed_voxels`]. The constructor requires factors
//! at most [`RESP_ONE`](crate::response::RESP_ONE), so masks never amplify;
//! the factor is identity outside the active `[from, until]` interval.
//! Rejected evidence adds no distance, source bit, or block record, and is
//! not free-space evidence.
//!
//! After evidence validation, a stamp in `mask.uncovered()` skips the whole
//! observation before map mutation, including carving. Since the window has
//! no spatial region, unrelated evidence at that instant is skipped too.
//! GPU uses the same host preflight; `DynamicsMask` carries no uncovered
//! report. `GapPolicy::DropCoverage` may report a window with no exclusion
//! volumes, and still triggers this suppression. A falsified sub-step that
//! the policy neither covers nor reports remains unmasked. See
//! [`crate::dynamics`] and `tests/exclusion.rs`; error precedence is on
//! [`CpuIntegrator::integrate_masked`].
//!
//! Masking uses measured locations, `obs.stamp`, and mask state only: no
//! clock, `HashMap`, or RNG. `element_admitted` shares the element
//! rule between marking and updating. Without gating volumes,
//! `mask_is_gating` skips per-element back-projection and per-voxel fixed-
//! point multiplication; the empty-mask check runs once per evidence handler.
//! [`HullPolicyParams::NO_ATTENUATION`](crate::dynamics::HullPolicyParams::NO_ATTENUATION)
//! is report-only; [`HullPolicyParams::SUPPRESS`](crate::dynamics::HullPolicyParams::SUPPRESS)
//! excludes entity returns when coverage is valid. Monotone weight scaling
//! uses [`apply_factor_q16`].
//!
//! # Fixed-point update
//!
//! For stored `(sdf,W,m2,sources)` and input `(d_fixed,w)`:
//!
//! - Encode distance `d` in `f64`, band-test there, cast to `f32`
//!   (nearest), then call [`sdf_to_fixed`]:
//!   `round(clamp(d/trunc,−1,1)·32767)`, ties away from zero and saturated
//!   at ±[`SDF_FIXED_ONE`](auga_core::map::SDF_FIXED_ONE).
//! - Mean: `sdf'=rnd((W·sdf+w·d_fixed)/(W+w))` in `i64`, with
//!   half-away-from-zero rounding and the **unclamped** denominator `W+w`.
//!   The rounded convex result is in range; saturation is defensive.
//! - Weight: `W'=min(W+w,W_max)` in `u32`, stored as `u16`. `w=0`
//!   returns the previous state; validation makes it unreachable through the
//!   integrator.
//! - Welford: `inc=rnd(w·(d_fixed−sdf)·(d_fixed−sdf')·256/32767²)` and
//!   `m2'=clamp(m2+inc,0,65535)`. Residuals share a sign, so the increment
//!   is non-negative; lower clamp is defensive, upper clamp is saturation.
//! - Set `sources'=sources|(1<<provider_bit)`; `rgb` is untouched.
//!
//! Range analysis prevents overflow; [`fuse_voxel`] documents each site.
//! The update does not panic.
//!
//! # `m2` units and limits
//!
//! The shared `u16` convention is Q8.8 squared normalized-band units:
//! `m2_norm=Σw·(d̂−ŝ)(d̂−ŝ')`, `d̂=d_fixed/32767`, and
//! `stored=round(m2_norm·256)` ([`M2_FIXED_ONE`]=256), saturated at
//! `u16::MAX`. Range is `0..=255.996` band². Each update adds at most
//! `4w`; with consistent weights and `W_max≤64`, `W·var≤256` fits.
//! Saturation starts above 256 band²: at `w=1`, after 64 maximally
//! contradictory updates (residual product 4), or ≈25,600 at residual
//! 0.1 band. Variance is then understated at `255.996/W` band². Raising
//! `W_max>64` requires revisiting the scale. One lsb is `1/256` band²: with `w=1`, residual
//! product below `1/512` band² (|residual| ≲0.0442 band, ≈4.4% of truncation)
//! rounds to zero; larger `w` lowers this floor as `1/√w`.
//!
//! # Evidence geometry and block marking
//!
//! Eligibility and distance are voxel-centric, functions of centre `c`
//! ([`voxel_center`]) and one observation. A voxel updates only if its
//! block is marked and its evidence rule passes: work can parallelize over
//! voxels while observations stay sequential.
//!
//! - **DepthMap:** Transform voxel centre `c` to sensor coordinates in `f64`; require `z_s>0`;
//!   project with `u_f=fx·x_s/z_s+cx`, `v_f=fy·y_s/z_s+cy` and use
//!   `(⌊u_f⌋,⌊v_f⌋)`. Out-of-image, invalid, non-finite, or non-positive
//!   depth leaves the voxel untouched. Let `d=depth[u,v]−z_s`; ignore
//!   `d<−trunc`. Without carving, update only `|d|≤trunc`. With
//!   [`ResponseParams::carve`], clamp `d>trunc` to `+trunc`
//!   (`d_fixed=+32767`), pushing sight-line voxels toward free space
//!   without creating a crossing. Each voxel projects to at most one pixel.
//! - **OrientedSurfacePoints:** for unit free-side normal `n`, update when
//!   `‖c−p‖≤trunc`, with `d=n·(c−p)` and `|d|≤‖c−p‖` for unit `n`.
//!   Multiple points apply in buffer order.
//! - **FreeSpaceRays:** For `origin→end`, let `L=‖end−origin‖`,
//!   `dir=(end−origin)/L`, `s=(c−origin)·dir`, and
//!   `r=‖(c−origin)−s·dir‖`. Update if `s_near≤s≤L` and
//!   `r≤voxel_size/2`, where `s_near=max(0,L−trunc)` without carving
//!   and `0` with carving. Set `d=L−s≥0`, clamped to `+trunc`; rays
//!   cannot create a crossing, and `s>L` stays untouched. Rays apply
//!   in buffer order.
//!
//! Conservative mark AABBs go through [`BlockAllocator`]: depth pixels use
//! the 8 corners through `(u,v)`, `(u+1,v)`, `(u,v+1)`, `(u+1,v+1)` at
//! `z=max(depth−trunc,0)` and `depth+trunc` (carving extends to `z=0`);
//! points use `[p−trunc,p+trunc]³`; rays use the update segment inflated by
//! `voxel_size/2`. Blocks use `edge=8·voxel_size` and
//! `⌊lo/edge⌋..=⌊hi/edge⌋`. Non-finite bounds, marks outside
//! [`MARK_LATTICE_HALF_BLOCKS`] (`−2¹⁹..2¹⁹` blocks, where normal-f32 voxel
//! centres stay inside their voxels; subnormal voxel sizes have no such
//! guarantee), or spans exceeding
//! [`MAX_MARK_SPAN_BLOCKS`] on any axis or in total are counted degenerate.
//! Long thin sight-lines can have AABBs spanning thousands of blocks, so
//! carved ones are split into equal pieces along their longest axis; every piece
//! must meet those limits and together mark at most [`MAX_CARVED_MARKS`]
//! blocks (up to 16 times a whole-AABB limit). Each equal piece's corner
//! AABB covers its convex segment and meets both per-axis and total limits;
//! ordinary band footprints span only a handful of blocks. Band-only marking
//! is unchanged and matches GPU host enumeration. Bounds follow
//! [`Map::allocate`] at block granularity: straddling blocks are accepted;
//! fully outside blocks rejected and counted; voxels are not clipped.
//!
//! # Order, weights, and metadata
//!
//! Observations run in caller order (replay sorts `(stamp,source_id,seq)`).
//! Elements mark in buffer order; block IDs sort and deduplicate before
//! compaction; voxels update x-fastest (`x+8·y+64·z`), with per-voxel
//! elements in buffer order. No hash order, atomics, or clock reads.
//!
//! Weight model: `w=w_provider·g(σ_geom)·h(incidence)·k(r)·m(σ_pose)·r(age)`. CPU applies provider weight, recency,
//! geometry/pose/range curves, normal-angle, and ray-confidence factors;
//! see [`crate::weights`] and [`crate::response`]. Curves default to
//! `1.0`. Timestamp uncertainty enters pose σ only with a speed bound:
//! `σ_eff=sqrt(σ_pose²+(v·stamp_std_dev)²)`. Buffers are length-checked only
//! when their curves are active. Incidence is neutral without both normal
//! and view direction; `Normals` evidence has no range.
//!
//! Recency is block-level: `age=block.last_update−obs.stamp`, using caller
//! times. If age exceeds [`ResponseParams::horizon`], the block is rejected
//! and counted. Otherwise `w_eff=rnd(w_provider·r/65536)` where `r` is
//! [`recency_q16`](age, τ). `age≤0` is
//! identity; rounded zero skips/counts the block. New blocks start at the
//! observation stamp. Contradiction decay precedes averaging on strict `sdf·d<0`, only
//! when `w_eff` exceeds [`ResponseParams::contradict_w_min`] and `W` exceeds
//! [`ResponseParams::contradict_weight_min`]:
//! `W←rnd(W·λ_q16/65536)`. At `λ_q16=65536` it is identity, and neutral
//! [`ResponseParams`] makes [`fuse_voxel_response`] bit-identical to
//! [`fuse_voxel`]; decay uses [`decay_weight`].
//!
//! Provider bits use raw [`ProviderId::get`] values `0..=7`; larger IDs
//! fail with [`IntegrateError::ProviderUnrepresentable`] before mutation.
//! Widening the bitmask changes map layout and saved CPU results; never
//! remap it silently.
//! Each updated block records `obs.stamp` and one saturating `obs_count`
//! increment ([`Map::record_observation`]). `GeometryEvidence::Normals`
//! fails with [`IntegrateError::UnsupportedEvidence`]; [`FrameRef`] must
//! be `World`, since another frame needs a pose query at `obs.stamp`.

use auga_core::config::FusionResponseConfig;
use auga_core::map::{
    BlockId, Map, MapError, VOXELS_PER_BLOCK, VOXELS_PER_SIDE, Voxel, VoxelIndex, sdf_to_fixed,
    voxel_center,
};
use auga_core::seam::geometry::is_unit_normal;
use auga_core::{
    Buf, Covariance3, Duration, FrameInstance, FrameRef, FrameTransformUncertainty,
    GeometryEvidence, GeometryObs, Intrinsics, OrientedPointUncertainty, Pose, ProviderId,
    RaySegment, RayUncertainty, Sensor, Timestamp, ValidityMask, World,
};

use crate::alloc::{AllocError, BlockAllocator};
use crate::dynamics::HullMask;
use crate::response::{
    ResponseError, ResponseParams, apply_factor_q16, attenuate_weight, decay_weight, derive_w_max,
    recency_q16,
};
use crate::weights::{ConfidenceCurve, LorentzCurve, WeightCurves, product_q16};

/// One normalised band-unit-squared of `m2` in stored `u16` units (Q8.8).
///
/// The chosen m2 scaling convention — see the [module docs](self) for the
/// unit, range, **saturation horizon** and **resolution floor**.
pub const M2_FIXED_ONE: u32 = 256;

/// Highest raw [`ProviderId`] representable in the per-voxel `u8` sources
/// bitmask (bit = raw id; 8 bits → ids `0 ..= 7`).
pub const MAX_PROVIDER_BIT: u32 = 7;

/// Largest number of blocks one marked AABB may span along any axis or in
/// total before its element is rejected as degenerate and counted. A carved
/// element longer than the total is marked piecewise (module docs, "Mark
/// phase").
///
/// A legitimate truncation-band footprint spans on the order of
/// `2·truncation_voxels/8 + 2` blocks; 1024 blocks (8192 voxels) is far
/// beyond any sane configuration and exists only to keep a corrupt
/// (finite but absurd) input from turning the mark loop into a hang.
pub const MAX_MARK_SPAN_BLOCKS: i64 = 1024;

/// Most blocks one carved element may mark when it is split into pieces
/// (module docs, "Mark phase"): 16 × [`MAX_MARK_SPAN_BLOCKS`]. A thin
/// sight-line marks at most 27 blocks per piece, so this admits one about
/// 600 blocks long; a longer or wider element is rejected as degenerate and
/// counted.
pub const MAX_CARVED_MARKS: i64 = 16 * MAX_MARK_SPAN_BLOCKS;

/// Half-extent of the mark lattice, in blocks per axis: the mark phase
/// touches only blocks `−2¹⁹ ..< 2¹⁹` on every axis, and an element whose
/// marked AABB leaves that range is rejected as degenerate and counted.
///
/// Every voxel of such a block has a global index `g` of at most 2²² in
/// magnitude, so `|g + ½| < 2²²` and, for any normal `f32` voxel size, its
/// `f32` centre ([`voxel_center`],
/// `(g + ½)·voxel_size`, one rounding) lands less than a quarter voxel from
/// the exact centre, inside the voxel. A subnormal voxel size, which
/// [`MapParams`](auga_core::map::MapParams) admits, carries no such bound.
/// Farther out the rounding can exceed half a voxel and an update would
/// classify a voxel by a centre lying in another voxel. The bound does not
/// depend on the (normal) voxel size, since 2¹⁹ blocks are 2²² voxels: about
/// 105 km from the origin at 2.5 cm voxels, 4,194 km at 1 m.
pub const MARK_LATTICE_HALF_BLOCKS: i64 = 1 << 19;

/// `32767²` — the fixed-point denominator of the m2 increment
/// (`d̂ = d_fixed/32767`, so the product of two residuals carries
/// `1/32767²`).
const SDF_ONE_SQUARED: i64 = 32767 * 32767;

/// Round-half-away-from-zero integer division: `rnd(n / d)` for `d > 0`.
///
/// Computed as `(2n + sign(n)·d) / (2d)` with truncating `i64` division —
/// exactly the rounding [`sdf_to_fixed`] applies on the encode side
/// (`f64::round` also ties away from zero), so the whole fixed-point spec
/// uses one rounding rule — [`crate::response`]'s factor arithmetic shares
/// this helper. Callers guarantee `2n + d` cannot overflow (range analysis
/// at each call site).
pub(crate) const fn div_round_half_away(n: i64, d: i64) -> i64 {
    let adj = if n >= 0 { d } else { -d };
    (2 * n + adj) / (2 * d)
}

/// The provider's bit position in the per-voxel `sources` mask, or `None`
/// when the raw id exceeds [`MAX_PROVIDER_BIT`].
///
/// The mapping is the identity on raw ids `0 ..= 7` (bit value
/// `1 << id`); it is deliberately not a modulo — aliasing two providers
/// onto one bit would silently falsify provenance.
#[must_use]
pub fn source_bit(provider: ProviderId) -> Option<u8> {
    if provider.get() <= MAX_PROVIDER_BIT {
        Some(1_u8 << provider.get())
    } else {
        None
    }
}

/// Applies one voxel update — **the fixed-point fusion spec**,
/// exactly as documented step by step in the [module docs](self).
///
/// `w == 0` returns
/// `prev` unchanged (documented no-op; unreachable via [`CpuIntegrator`]).
///
/// `rgb` passes through untouched. No panic is possible: the denominator
/// is `≥ 1` for `w ≥ 1` and every intermediate fits `i64` (worked bounds
/// inline).
///
/// ```
/// use auga_core::map::Voxel;
/// use auga_fusion::cpu::fuse_voxel;
/// // First observation of an empty voxel adopts d exactly:
/// let v = fuse_voxel(Voxel::default(), 16384, 1, 64, 0b1);
/// assert_eq!((v.sdf, v.weight, v.m2, v.sources), (16384, 1, 0, 0b1));
/// ```
#[must_use]
pub fn fuse_voxel(prev: Voxel, d_fixed: i16, w: u16, w_max: u16, source_mask_bit: u8) -> Voxel {
    if w == 0 {
        return prev; // documented no-op — keeps the function total.
    }
    let w_old = i64::from(prev.weight);
    let w_obs = i64::from(w);

    // Step 2 — mean. |numerator| ≤ 65535·32767 + 65535·32767 < 2^33, and
    // the rounding helper doubles it: < 2^34 ≪ i64::MAX. Denominator is
    // the UNCLAMPED W + w (≤ 131070), exactly as the specification writes it.
    let den = w_old + w_obs;
    let num = w_old * i64::from(prev.sdf) + w_obs * i64::from(d_fixed);
    // A rounded convex combination of lattice points in [−32767, 32767]
    // stays in range; the clamp is explicit defence, not a reachable path.
    #[allow(clippy::cast_possible_truncation)] // clamped into i16 range
    let sdf_new = div_round_half_away(num, den).clamp(-32767, 32767) as i16;

    // Step 3 — weight, computed in u32 so W + w cannot wrap.
    let w_sum = u32::from(prev.weight) + u32::from(w);
    #[allow(clippy::cast_possible_truncation)] // min() with a u16 value
    let weight_new = w_sum.min(u32::from(w_max)) as u16;

    // Step 4 — Welford m2. Residuals in fixed units; |r| ≤ 65534, so
    // |w·r0·r1·256| ≤ 65535·65534·65534·256 < 2^57, doubled < 2^58 — no
    // overflow. The increment is mathematically ≥ 0 (sdf_new lies between
    // prev.sdf and d_fixed — monotone rounding between integer
    // endpoints); the lower clamp is defence, the upper clamp is the
    // documented Q8.8 saturation edge.
    let r0 = i64::from(d_fixed) - i64::from(prev.sdf);
    let r1 = i64::from(d_fixed) - i64::from(sdf_new);
    let inc = div_round_half_away(w_obs * r0 * r1 * i64::from(M2_FIXED_ONE), SDF_ONE_SQUARED);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // clamped into u16 range
    let m2_new = (i64::from(prev.m2) + inc).clamp(0, i64::from(u16::MAX)) as u16;

    Voxel {
        sdf: sdf_new,
        weight: weight_new,
        m2: m2_new,
        rgb: prev.rgb,
        sources: prev.sources | source_mask_bit,
    }
}

/// Applies one fixed-point voxel update with contradiction decay and the configured response parameters.
///
/// ```
/// use auga_core::map::Voxel;
/// use auga_fusion::cpu::{fuse_voxel, fuse_voxel_response};
/// use auga_fusion::response::{RESP_ONE, ResponseParams};
/// let prev = Voxel { sdf: -4096, weight: 64, m2: 0, rgb: [0; 3], sources: 1 };
/// // Neutral response: bit-identical to the identity update.
/// let neutral = fuse_voxel_response(prev, 32767, 1, 64, 1, &ResponseParams::NEUTRAL);
/// assert_eq!(neutral, fuse_voxel(prev, 32767, 1, 64, 1));
/// // λ = 0.5: the sign flip halves the stored weight before averaging.
/// let half = ResponseParams { lambda_q16: RESP_ONE / 2, ..ResponseParams::NEUTRAL };
/// let decayed = fuse_voxel_response(prev, 32767, 1, 64, 1, &half);
/// assert_eq!(decayed, fuse_voxel(Voxel { weight: 32, ..prev }, 32767, 1, 64, 1));
/// ```
#[must_use]
pub fn fuse_voxel_response(
    prev: Voxel,
    d_fixed: i16,
    w: u16,
    w_max: u16,
    source_mask_bit: u8,
    response: &ResponseParams,
) -> Voxel {
    if w == 0 {
        return prev; // same documented no-op as fuse_voxel
    }
    // Strict sign flip: the i32 product of two i16s cannot overflow.
    let flips = i32::from(prev.sdf) * i32::from(d_fixed) < 0;
    let confident = w > response.contradict_w_min && prev.weight > response.contradict_weight_min;
    let base = if flips && confident {
        Voxel {
            weight: decay_weight(prev.weight, response.lambda_q16),
            ..prev
        }
    } else {
        prev
    };
    fuse_voxel(base, d_fixed, w, w_max, source_mask_bit)
}

/// Validated construction parameters for [`CpuIntegrator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntegratorParams {
    /// Weight cap `W_max`, integer weight units, `≥ 1`.
    pub w_max: u16,
    /// The provider base weight `w_provider`, integer weight units, `≥ 1`.
    pub w_provider: u16,
}

/// Counters returned by one [`CpuIntegrator::integrate`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct IntegrateStats {
    /// Voxel updates applied ([`fuse_voxel`] executions).
    pub fused_updates: u64,
    /// Blocks that received at least one voxel update (each also got one
    /// [`Map::record_observation`](auga_core::map::Map::record_observation)).
    pub updated_blocks: usize,
    /// Elements skipped by the validity mask or carrying non-finite /
    /// non-positive measured values.
    pub skipped_invalid: usize,
    /// Elements rejected as geometrically degenerate: zero-length rays,
    /// non-finite geometry, or a marked AABB leaving the mark lattice
    /// ([`MARK_LATTICE_HALF_BLOCKS`]) or
    /// exceeding [`MAX_MARK_SPAN_BLOCKS`] along any axis or in total (for a
    /// carved element: along any axis, in total in any of its pieces, or
    /// [`MAX_CARVED_MARKS`] over all its pieces).
    pub skipped_degenerate: usize,
    /// Blocks skipped because their timestamps fail the recency limit.
    pub rejected_stale_blocks: usize,
    /// Block updates inside the horizon whose recency-attenuated weight
    /// rounded to zero. These blocks are skipped and counted.
    pub faded_out_blocks: usize,
    /// Voxels skipped because their update weight rounded to zero.
    pub faded_out_voxels: u64,
    /// Counted once per element in the mark pass — a refused element marks
    /// no block and reaches no voxel.
    ///
    /// Zero when the mask is empty. A non-zero value means the mask refused
    /// one or more elements.
    pub excluded_elements: usize,
    /// Counted over candidate voxels of allocated marked blocks — *not*
    /// over updates that would otherwise have happened: a voxel inside an
    /// active exclusion is counted even if no element's per-voxel rule
    /// would have accepted it. It is a measure of masked volume, not of
    /// prevented writes.
    pub suppressed_voxels: u64,
    /// Whole observations skipped because their stamp fell inclusively in
    /// a reported uncovered window. This is `0` or `1` per call and is zero
    /// whenever no uncovered window contains the observation stamp.
    pub suppressed_observations: u64,
    /// Reason of the first matching uncovered window in mask order; `None`
    /// when the observation was not suppressed. Always `None` when the mask
    /// has no uncovered window.
    pub suppression_reason: Option<crate::dynamics::UncoveredReason>,
}

fn checked_pixel_count(width: usize, height: usize) -> Option<usize> {
    width.checked_mul(height)
}

fn checked_image_pixel_count(width: u32, height: u32) -> Option<usize> {
    let width = usize::try_from(width).ok()?;
    let height = usize::try_from(height).ok()?;
    checked_pixel_count(width, height)
}

/// A failure to integrate an observation.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum IntegrateError {
    /// A constructor parameter failed validation.
    #[error("invalid integrator parameter: {what}")]
    InvalidParams {
        /// What was wrong.
        what: &'static str,
    },
    /// See the
    /// [module docs](self) for the reason in each case.
    #[error("unsupported evidence: {what}")]
    UnsupportedEvidence {
        /// Why the evidence is rejected.
        what: &'static str,
    },
    /// The provider's raw id exceeds [`MAX_PROVIDER_BIT`] and cannot be
    /// recorded in the `u8` sources mask without aliasing.
    #[error("provider id {provider} exceeds sources-bitmask bit {max}", max = MAX_PROVIDER_BIT)]
    ProviderUnrepresentable {
        /// The offending provider.
        provider: ProviderId,
    },
    /// The evidence buffers disagree with each other or with the stated
    /// layout (e.g. depth length ≠ width·height, validity length
    /// mismatch).
    #[error("malformed evidence: {what}")]
    MalformedEvidence {
        /// Which lengths disagree.
        what: &'static str,
    },
    /// A supplied normal is not finite and unit length within the geometry
    /// geometry code's f32 tolerance.
    #[error("invalid normal at evidence index {index}: expected unit length")]
    InvalidNormal {
        /// Index of the invalid normal in the evidence buffer.
        index: usize,
    },
    /// The per-observation block mark buffer could not grow.
    #[error("block mark allocation error: {0}")]
    Allocation(#[from] AllocError),
    /// A map-model error. Pool exhaustion is the only reachable map error.
    /// bounds rejections are counted instead.
    #[error("map error: {0}")]
    Map(#[from] MapError),
    /// Response parameter validation failed during integration.
    #[error("response parameter error: {0}")]
    Response(#[from] ResponseError),
}

/// The fixed CPU reference backend: hand-written, sequential, deterministic. One instance is owned by the map's single owner
/// and reused across observations.
///
/// See the [module docs](self) for the complete update-law, traversal and
/// iteration-order specification this type implements.
///
/// ```
/// use auga_core::map::{Map, MapParams};
/// use auga_fusion::cpu::{CpuIntegrator, IntegratorParams};
/// let mut integrator = CpuIntegrator::new(IntegratorParams {
///     w_max: 64,
///     w_provider: 1,
/// })
/// .unwrap();
/// let map = Map::new(MapParams {
///     voxel_size: 0.05,
///     truncation_voxels: 4.0,
///     block_capacity: 128,
///     bounds: None,
/// })
/// .unwrap();
/// # let _ = (integrator, map);
/// ```
#[derive(Debug, Clone)]
pub struct CpuIntegrator {
    params: IntegratorParams,
    response: ResponseParams,
    weight_curves: WeightCurves,
    alloc: BlockAllocator,
    /// Reused sorted-unique snapshot of the current observation's marked
    /// blocks — the update pass traverses exactly this, in order.
    candidates: Vec<BlockId>,
}

enum BlockWeight {
    /// Update the block's voxels with this effective weight (`≥ 1`).
    Apply(u16),
    /// `age > horizon`: reject and count.
    RejectStale,
    /// Attenuated weight rounded to zero: skip and count.
    FadedOut,
}

impl CpuIntegrator {
    /// Creates an integrator from validated parameters with the neutral
    /// response triad ([`ResponseParams::NEUTRAL`]).
    ///
    /// # Errors
    ///
    /// [`IntegrateError::InvalidParams`] when `w_max` or `w_provider` is
    /// zero. Zero weight would make every update a no-op.
    pub fn new(params: IntegratorParams) -> Result<Self, IntegrateError> {
        Self::with_response(params, ResponseParams::NEUTRAL)
    }

    /// Creates an integrator from validated parameters and an explicit
    /// response triad.
    ///
    /// # Errors
    ///
    /// [`IntegrateError::InvalidParams`] as [`CpuIntegrator::new`];
    /// [`IntegrateError::Response`] when `response` fails
    /// [`ResponseParams::validate`].
    pub fn with_response(
        params: IntegratorParams,
        response: ResponseParams,
    ) -> Result<Self, IntegrateError> {
        if params.w_max == 0 {
            return Err(IntegrateError::InvalidParams {
                what: "w_max must be >= 1",
            });
        }
        if params.w_provider == 0 {
            return Err(IntegrateError::InvalidParams {
                what: "w_provider must be >= 1",
            });
        }
        response.validate()?;
        Ok(Self {
            params,
            response,
            weight_curves: WeightCurves::NEUTRAL,
            alloc: BlockAllocator::new(),
            candidates: Vec::new(),
        })
    }

    /// Creates an integrator from a schema'd [`FusionResponseConfig`].
    /// [`derive_w_max`] derives `W_max` from `target_forget_seconds` and
    /// `obs_rate_hz`. [`ResponseParams::from_config`] supplies
    /// the response triad. `w_provider` remains a separate, per-provider
    /// argument outside the map-wide response config.
    ///
    /// # Errors
    ///
    /// [`IntegrateError::Response`] when the config violates its schema
    /// bounds or [`derive_w_max`] rejects an input.
    /// [`IntegrateError::InvalidParams`] when `w_provider` is zero.
    pub fn from_config(
        config: &FusionResponseConfig,
        w_provider: u16,
    ) -> Result<Self, IntegrateError> {
        let w_max = derive_w_max(config.target_forget_seconds, config.obs_rate_hz)?;
        let response = ResponseParams::from_config(config)?;
        Self::with_response(IntegratorParams { w_max, w_provider }, response)
    }

    /// The validated parameters.
    #[must_use]
    pub const fn params(&self) -> &IntegratorParams {
        &self.params
    }

    /// The validated response triad.
    #[must_use]
    pub const fn response(&self) -> &ResponseParams {
        &self.response
    }

    /// Neutral defaults preserve the existing
    /// integration result exactly.
    #[must_use]
    pub fn with_weight_curves(mut self, curves: WeightCurves) -> Self {
        self.weight_curves = curves;
        self
    }

    /// Returns the two-phase allocator and its cumulative bounds and
    /// unmappable-rejection counters.
    #[must_use]
    pub const fn allocator(&self) -> &BlockAllocator {
        &self.alloc
    }

    /// Integrates one observation into `map` per the documented spec.
    /// Observations are sequential: the caller supplies them in replay
    /// order (`(stamp, source_id, seq)`).
    ///
    /// This call uses an empty
    /// [`HullMask`], so the deployment explicitly
    /// excludes nothing. Its weight factor is
    /// [`RESP_ONE`](crate::response::RESP_ONE) everywhere and
    /// `apply_factor_q16(w, RESP_ONE) == w` exactly.
    ///
    /// # Errors
    ///
    /// [`IntegrateError::ProviderUnrepresentable`] for a provider id
    /// above [`MAX_PROVIDER_BIT`];
    /// [`IntegrateError::UnsupportedEvidence`] for `Normals` evidence or
    /// a non-`World` evidence frame;
    /// [`IntegrateError::MalformedEvidence`] for inconsistent buffer
    /// lengths;
    /// [`IntegrateError::InvalidNormal`] when an active oriented point has a
    /// non-finite or non-unit normal;
    /// [`IntegrateError::Allocation`] when the observation's mark buffer
    /// cannot be reserved;
    /// [`IntegrateError::Map`] when block allocation exhausts the pool. The
    /// capacity check happens before mutation, so the map remains untouched.
    /// Bounds rejections are counted, not returned as errors.
    pub fn integrate(
        &mut self,
        map: &mut Map,
        obs: &GeometryObs,
    ) -> Result<IntegrateStats, IntegrateError> {
        self.integrate_masked(map, obs, &HullMask::empty())
    }

    /// `mask` is the dynamics policy's report for a window containing
    /// `obs.stamp`. For [`MocapHull`](crate::dynamics::MocapHull), it is the
    /// result of [`plan`](crate::dynamics::MocapHull::plan) over that window.
    /// Exclusions are time-indexed: if an interval does not cover
    /// `obs.stamp`, its volume excludes nothing, regardless of its distance
    /// from the evidence. This follows
    /// [`HullMask::weight_factor_q16`](crate::dynamics::HullMask::weight_factor_q16).
    ///
    /// This makes
    /// the call bit-identical to
    /// [`integrate`](Self::integrate) — which is defined as exactly that
    /// call.
    ///
    /// If `obs.stamp` falls inside an uncovered window, the integrator skips
    /// the whole observation. The report has no spatial region, so this
    /// over-excludes every body and all evidence at that instant. The frozen
    /// [`DynamicsMask`](auga_core::DynamicsMask) carries no uncovered
    /// windows. The GPU integrator's `integrate_masked` applies this rule.
    ///
    /// # Errors
    ///
    /// The same errors as [`integrate`](Self::integrate). A mask-refused
    /// element is counted and does not produce an error.
    pub fn integrate_masked(
        &mut self,
        map: &mut Map,
        obs: &GeometryObs,
        mask: &HullMask,
    ) -> Result<IntegrateStats, IntegrateError> {
        let Some(bit) = source_bit(obs.provider) else {
            return Err(IntegrateError::ProviderUnrepresentable {
                provider: obs.provider,
            });
        };
        let matching_window = mask
            .uncovered()
            .iter()
            .find(|window| window.from <= obs.stamp && obs.stamp <= window.until);
        if let Some(window) = matching_window {
            // Preserve the evidence errors that the ordinary path returns
            // before it can mutate the map. Run this preflight only for a
            // suppressed observation; ordinary calls keep their one pass.
            let geometry_active = !matches!(self.weight_curves.geometry, LorentzCurve::Neutral);
            match &obs.evidence {
                GeometryEvidence::DepthMap {
                    depth,
                    intrinsics,
                    uncertainty,
                    ..
                } => {
                    let pixels = checked_image_pixel_count(intrinsics.width(), intrinsics.height())
                        .ok_or(IntegrateError::MalformedEvidence {
                            what: "depth buffer length != width * height",
                        })?;
                    if depth.len() != pixels {
                        return Err(IntegrateError::MalformedEvidence {
                            what: "depth buffer length != width * height",
                        });
                    }
                    if obs.validity.len() != depth.len() {
                        return Err(IntegrateError::MalformedEvidence {
                            what: "validity length != depth buffer length",
                        });
                    }
                    if geometry_active && uncertainty.range_std_dev.len() != depth.len() {
                        return Err(IntegrateError::MalformedEvidence {
                            what: "range uncertainty length != depth buffer length",
                        });
                    }
                }
                GeometryEvidence::OrientedSurfacePoints {
                    xyz,
                    normals,
                    frame,
                    uncertainty,
                } => {
                    require_world_frame(frame)?;
                    if xyz.len() != normals.len() {
                        return Err(IntegrateError::MalformedEvidence {
                            what: "xyz length != normals length",
                        });
                    }
                    if obs.validity.len() != xyz.len() {
                        return Err(IntegrateError::MalformedEvidence {
                            what: "validity length != point count",
                        });
                    }
                    if geometry_active && uncertainty.position_covariance.len() != xyz.len() {
                        return Err(IntegrateError::MalformedEvidence {
                            what: "position uncertainty length != point count",
                        });
                    }
                    if !matches!(self.weight_curves.normal_angle, LorentzCurve::Neutral)
                        && uncertainty.normal_angular_std_dev.len() != xyz.len()
                    {
                        return Err(IntegrateError::MalformedEvidence {
                            what: "normal angular uncertainty length != point count",
                        });
                    }
                    validate_normals(normals.as_slice(), &obs.validity)?;
                }
                GeometryEvidence::FreeSpaceRays {
                    rays,
                    frame,
                    uncertainty,
                } => {
                    require_world_frame(frame)?;
                    if obs.validity.len() != rays.len() {
                        return Err(IntegrateError::MalformedEvidence {
                            what: "validity length != ray count",
                        });
                    }
                    if !matches!(self.weight_curves.ray_confidence, ConfidenceCurve::Neutral)
                        && uncertainty.confidence.len() != rays.len()
                    {
                        return Err(IntegrateError::MalformedEvidence {
                            what: "confidence length != ray count",
                        });
                    }
                }
                GeometryEvidence::Normals { .. } => {
                    return Err(IntegrateError::UnsupportedEvidence {
                        what: "Normals carry orientation without range; no per-voxel signed \
                           distance exists for them",
                    });
                }
            }
            return Ok(IntegrateStats {
                suppressed_observations: 1,
                suppression_reason: Some(window.reason),
                ..IntegrateStats::default()
            });
        }
        let mut stats = IntegrateStats::default();
        match &obs.evidence {
            GeometryEvidence::DepthMap {
                depth,
                intrinsics,
                view,
                uncertainty,
            } => self.integrate_depth(
                map,
                obs,
                depth,
                intrinsics,
                view,
                uncertainty,
                bit,
                mask,
                &mut stats,
            )?,
            GeometryEvidence::OrientedSurfacePoints {
                xyz,
                normals,
                frame,
                uncertainty,
            } => {
                require_world_frame(frame)?;
                self.integrate_points(map, obs, xyz, normals, uncertainty, bit, mask, &mut stats)?;
            }
            GeometryEvidence::Normals { .. } => {
                return Err(IntegrateError::UnsupportedEvidence {
                    what: "Normals carry orientation without range; no per-voxel signed \
                           distance exists for them",
                });
            }
            GeometryEvidence::FreeSpaceRays {
                rays,
                frame,
                uncertainty,
            } => {
                require_world_frame(frame)?;
                self.integrate_rays(map, obs, rays, uncertainty, bit, mask, &mut stats)?;
            }
        }
        Ok(stats)
    }

    /// Snapshot the marked blocks (sorted, deduplicated) into
    /// `self.candidates`, then run the two-phase compact. The update pass
    /// traverses exactly this snapshot in sorted order.
    fn compact_marks(&mut self, map: &mut Map, obs: &GeometryObs) -> Result<(), IntegrateError> {
        self.candidates.clear();
        // Reserve fallibly before copying: the mark count is input-sized,
        // and a failure here leaves the map untouched.
        self.candidates
            .try_reserve(self.alloc.marks().len())
            .map_err(|_| AllocError::ReserveFailed)?;
        self.candidates.extend_from_slice(self.alloc.marks());
        self.candidates.sort_unstable();
        self.candidates.dedup();
        self.alloc.compact(map, obs.stamp)?;
        Ok(())
    }

    fn block_weight(&self, map: &Map, id: BlockId, stamp: Timestamp) -> BlockWeight {
        let Some(meta) = map.meta(id) else {
            return BlockWeight::Apply(self.params.w_provider);
        };
        let age_ns = i128::from(meta.last_update.as_nanos()) - i128::from(stamp.as_nanos());
        if age_ns > i128::from(self.response.horizon.as_nanos()) {
            return BlockWeight::RejectStale;
        }
        // Positive ages that reach this point are bounded by the i64 horizon.
        // Clamp only negative ages outside Duration's range, matching the
        // saturating Timestamp subtraction's prior identity-recency behavior.
        let age =
            Duration::from_nanos(age_ns.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64);
        let w = attenuate_weight(self.params.w_provider, recency_q16(age, self.response.tau));
        if w == 0 {
            BlockWeight::FadedOut
        } else {
            BlockWeight::Apply(w)
        }
    }

    /// Applies the recency limit to one candidate block and counts rejections in
    /// `stats`; `None` means "skip this block".
    fn gated_weight(
        &self,
        map: &Map,
        id: BlockId,
        stamp: Timestamp,
        stats: &mut IntegrateStats,
    ) -> Option<u16> {
        match self.block_weight(map, id, stamp) {
            BlockWeight::Apply(w) => Some(w),
            BlockWeight::RejectStale => {
                stats.rejected_stale_blocks += 1;
                None
            }
            BlockWeight::FadedOut => {
                stats.faded_out_blocks += 1;
                None
            }
        }
    }

    /// DepthMap integration — mark, compact, projective update (module
    /// docs, "DepthMap").
    #[allow(clippy::too_many_arguments)] // spec clarity over bundling
    fn integrate_depth(
        &mut self,
        map: &mut Map,
        obs: &GeometryObs,
        depth: &Buf<f32>,
        intrinsics: &Intrinsics,
        view: &Pose<Sensor, World>,
        uncertainty: &auga_core::DepthUncertainty,
        bit: u8,
        mask: &HullMask,
        stats: &mut IntegrateStats,
    ) -> Result<(), IntegrateError> {
        let width =
            usize::try_from(intrinsics.width()).map_err(|_| IntegrateError::MalformedEvidence {
                what: "depth buffer length != width * height",
            })?;
        let height = usize::try_from(intrinsics.height()).map_err(|_| {
            IntegrateError::MalformedEvidence {
                what: "depth buffer length != width * height",
            }
        })?;
        let pixels =
            checked_pixel_count(width, height).ok_or(IntegrateError::MalformedEvidence {
                what: "depth buffer length != width * height",
            })?;
        if depth.len() != pixels {
            return Err(IntegrateError::MalformedEvidence {
                what: "depth buffer length != width * height",
            });
        }
        if obs.validity.len() != depth.len() {
            return Err(IntegrateError::MalformedEvidence {
                what: "validity length != depth buffer length",
            });
        }
        let geometry_active = !matches!(self.weight_curves.geometry, LorentzCurve::Neutral);
        if geometry_active && uncertainty.range_std_dev.len() != depth.len() {
            return Err(IntegrateError::MalformedEvidence {
                what: "range uncertainty length != depth buffer length",
            });
        }
        let trunc = f64::from(map.truncation_distance());
        let pixels = depth.as_slice();
        let gating = mask_is_gating(mask);

        // ---- Mark phase: pixel-frustum-slab AABBs, pixel index order.
        self.alloc.clear_marks();
        self.alloc.try_reserve_marks(depth.len())?;
        for v in 0..height {
            for u in 0..width {
                let idx = v * width + u;
                let Some(d_pix) = valid_depth(pixels, &obs.validity, idx) else {
                    stats.skipped_invalid += 1;
                    continue;
                };
                if gating
                    && !element_admitted(
                        mask,
                        depth_hit_world(intrinsics, view, u, v, d_pix),
                        obs.stamp,
                    )
                {
                    stats.excluded_elements += 1;
                    continue;
                }
                // 8 slab corners: 4 pixel corners × 2 band depths (z
                // clamped at the apex — the slab is convex, so its corner
                // AABB contains every centre the projective rule accepts).
                // Carving extends the slab to the apex: the whole
                // sight-line updates, not just the band (module docs).
                let carve = self.response.carve;
                let z0 = if carve { 0.0 } else { (d_pix - trunc).max(0.0) };
                let z1 = d_pix + trunc;
                // The slab between depths `z(ta)` and `z(tb)`, `t ∈ [0, 1]`
                // spanning `z0 ..= z1` (exact at both ends): a z-section of
                // the convex slab is convex, so its corner AABB contains it.
                let slab = |ta: f64, tb: f64| {
                    let za = z0 + ta * (z1 - z0);
                    let zb = if tb >= 1.0 { z1 } else { z0 + tb * (z1 - z0) };
                    let mut lo = [f64::INFINITY; 3];
                    let mut hi = [f64::NEG_INFINITY; 3];
                    for z in [za, zb] {
                        for (du, dv) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
                            let x = (u as f64 + du - intrinsics.cx()) / intrinsics.fx() * z;
                            let y = (v as f64 + dv - intrinsics.cy()) / intrinsics.fy() * z;
                            let p = view.transform_point([x, y, z]);
                            for axis in 0..3 {
                                lo[axis] = lo[axis].min(p[axis]);
                                hi[axis] = hi[axis].max(p[axis]);
                            }
                        }
                    }
                    (lo, hi)
                };
                let marked = if carve {
                    self.mark_carved(map, slab)?
                } else {
                    let (lo, hi) = slab(0.0, 1.0);
                    self.mark_aabb(map, lo, hi)?
                };
                if !marked {
                    stats.skipped_degenerate += 1;
                }
            }
        }
        self.compact_marks(map, obs)?;

        // ---- Update phase: sorted blocks, x-fastest voxels, projective
        // rule (each voxel maps to at most one pixel).
        let world_to_sensor = view.inverse();
        let voxel_size = map.voxel_size();
        let w_max = self.params.w_max;
        let pose_factor = if self.weight_curves.is_neutral() {
            1.0
        } else {
            self.weight_curves
                .pose
                .factor(self.weight_curves.effective_pose_sigma(
                    frame_pose_sigma(&uncertainty.view),
                    uncertainty.view.stamp_std_dev,
                ))
        };
        let carve = self.response.carve;
        for &id in &self.candidates {
            let Some(w) = self.gated_weight(map, id, obs.stamp, stats) else {
                continue; // rejected stale or fully faded — counted
            };
            let mut updated_any = false;
            for linear in 0..VOXELS_PER_BLOCK {
                let Some(vi) = VoxelIndex::from_linear(linear) else {
                    continue; // unreachable: linear < 512 by loop bound
                };
                let c = voxel_center(id, vi, voxel_size);
                let Some(w) = masked_weight(gating, mask, c, obs.stamp, w, stats) else {
                    continue;
                };
                let s = world_to_sensor.transform_point([
                    f64::from(c[0]),
                    f64::from(c[1]),
                    f64::from(c[2]),
                ]);
                if s[2] <= 0.0 {
                    continue; // behind the camera
                }
                let u_f = (s[0] / s[2]) * intrinsics.fx() + intrinsics.cx();
                let v_f = (s[1] / s[2]) * intrinsics.fy() + intrinsics.cy();
                if !(u_f >= 0.0 && u_f < width as f64 && v_f >= 0.0 && v_f < height as f64) {
                    continue; // outside the image
                }
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                // floor of a value already range-checked into [0, width/height)
                let (u_px, v_px) = (u_f.floor() as usize, v_f.floor() as usize);
                let idx = v_px * width + u_px;
                let Some(d_pix) = valid_depth(pixels, &obs.validity, idx) else {
                    continue; // invalid pixel: untouched (counted at mark)
                };
                let w = if self.weight_curves.is_neutral() {
                    w
                } else {
                    let geometry_factor = if geometry_active {
                        let Some(range_sigma) = uncertainty.range_std_dev.as_slice().get(idx)
                        else {
                            return Err(IntegrateError::MalformedEvidence {
                                what: "range uncertainty missing a depth pixel",
                            });
                        };
                        self.weight_curves
                            .geometry
                            .factor(f64::from(range_sigma.get()))
                    } else {
                        1.0
                    };
                    let ray_range = pixel_range(intrinsics, u_px, v_px, d_pix);
                    let factor = product_q16(&[
                        pose_factor,
                        geometry_factor,
                        self.weight_curves.range.factor(ray_range),
                    ]);
                    apply_factor_q16(w, factor)
                };
                // The same element test the mark pass applied — one shared
                // function, so acceptance cannot diverge (counted at mark).
                if gating
                    && !element_admitted(
                        mask,
                        depth_hit_world(intrinsics, view, u_px, v_px, d_pix),
                        obs.stamp,
                    )
                {
                    continue;
                }
                let d = d_pix - s[2]; // projective z-difference, metres
                if d < -trunc {
                    continue; // occluded side: always untouched
                }
                if d > trunc && !carve {
                    continue; // far free side: untouched without carving;
                    // with carving the encode clamps d at +trunc
                }
                if w == 0 {
                    stats.faded_out_voxels = stats.faded_out_voxels.saturating_add(1);
                    continue;
                }
                if fuse_at(map, id, vi, d, w, w_max, bit, &self.response) {
                    stats.fused_updates += 1;
                    updated_any = true;
                }
            }
            if updated_any {
                map.record_observation(id, obs.stamp);
                stats.updated_blocks += 1;
            }
        }
        Ok(())
    }

    /// OrientedSurfacePoints integration — influence-ball rule (module
    /// docs, "OrientedSurfacePoints").
    #[allow(clippy::too_many_arguments)] // spec clarity over bundling
    fn integrate_points(
        &mut self,
        map: &mut Map,
        obs: &GeometryObs,
        xyz: &Buf<[f32; 3]>,
        normals: &Buf<[f32; 3]>,
        uncertainty: &OrientedPointUncertainty,
        bit: u8,
        mask: &HullMask,
        stats: &mut IntegrateStats,
    ) -> Result<(), IntegrateError> {
        if xyz.len() != normals.len() {
            return Err(IntegrateError::MalformedEvidence {
                what: "xyz length != normals length",
            });
        }
        if obs.validity.len() != xyz.len() {
            return Err(IntegrateError::MalformedEvidence {
                what: "validity length != point count",
            });
        }
        let geometry_active = !matches!(self.weight_curves.geometry, LorentzCurve::Neutral);
        if geometry_active && uncertainty.position_covariance.len() != xyz.len() {
            return Err(IntegrateError::MalformedEvidence {
                what: "position uncertainty length != point count",
            });
        }
        let normal_angle_active = !matches!(self.weight_curves.normal_angle, LorentzCurve::Neutral);
        if normal_angle_active && uncertainty.normal_angular_std_dev.len() != xyz.len() {
            return Err(IntegrateError::MalformedEvidence {
                what: "normal angular uncertainty length != point count",
            });
        }
        let trunc = f64::from(map.truncation_distance());
        let points = xyz.as_slice();
        let norms = normals.as_slice();
        let gating = mask_is_gating(mask);

        // Validate every contributing normal before marking or allocating any
        // block, so malformed oriented evidence cannot partially mutate map.
        validate_normals(norms, &obs.validity)?;

        // ---- Mark phase: influence-ball AABBs, point index order.
        self.alloc.clear_marks();
        self.alloc.try_reserve_marks(points.len())?;
        for i in 0..points.len() {
            if obs.validity.get(i) != Some(true) {
                stats.skipped_invalid += 1;
                continue;
            }
            let (Some(p), Some(n)) = (finite3(points[i]), finite3(norms[i])) else {
                stats.skipped_invalid += 1;
                continue;
            };
            let _ = n;
            if gating && !element_admitted(mask, points[i], obs.stamp) {
                stats.excluded_elements += 1;
                continue;
            }
            let lo = [p[0] - trunc, p[1] - trunc, p[2] - trunc];
            let hi = [p[0] + trunc, p[1] + trunc, p[2] + trunc];
            if !self.mark_aabb(map, lo, hi)? {
                stats.skipped_degenerate += 1;
            }
        }
        self.compact_marks(map, obs)?;

        // ---- Update phase: sorted blocks, x-fastest voxels, points in
        // index order per voxel (the documented sequential-within-voxel
        // order a GPU voxel thread reproduces).
        let voxel_size = map.voxel_size();
        let w_max = self.params.w_max;
        let pose_factor = if self.weight_curves.is_neutral() {
            1.0
        } else {
            self.weight_curves
                .pose
                .factor(self.weight_curves.effective_pose_sigma(
                    frame_pose_sigma(&uncertainty.frame),
                    uncertainty.frame.stamp_std_dev,
                ))
        };
        for &id in &self.candidates {
            let Some(w) = self.gated_weight(map, id, obs.stamp, stats) else {
                continue; // rejected stale or fully faded — counted
            };
            let mut updated_any = false;
            for linear in 0..VOXELS_PER_BLOCK {
                let Some(vi) = VoxelIndex::from_linear(linear) else {
                    continue; // unreachable: linear < 512 by loop bound
                };
                let c32 = voxel_center(id, vi, voxel_size);
                let Some(w) = masked_weight(gating, mask, c32, obs.stamp, w, stats) else {
                    continue;
                };
                let c = [f64::from(c32[0]), f64::from(c32[1]), f64::from(c32[2])];
                for i in 0..points.len() {
                    if obs.validity.get(i) != Some(true) {
                        continue;
                    }
                    let (Some(p), Some(n)) = (finite3(points[i]), finite3(norms[i])) else {
                        continue;
                    };
                    let w = if self.weight_curves.is_neutral() {
                        w
                    } else {
                        let geometry_factor = if geometry_active {
                            let Some(covariance) =
                                uncertainty.position_covariance.as_slice().get(i)
                            else {
                                return Err(IntegrateError::MalformedEvidence {
                                    what: "position uncertainty missing a point",
                                });
                            };
                            self.weight_curves
                                .geometry
                                .factor(normal_projected_sigma(covariance, n))
                        } else {
                            1.0
                        };
                        let normal_factor = if normal_angle_active {
                            let Some(sigma) = uncertainty.normal_angular_std_dev.as_slice().get(i)
                            else {
                                return Err(IntegrateError::MalformedEvidence {
                                    what: "normal angular uncertainty missing a point",
                                });
                            };
                            self.weight_curves
                                .normal_angle
                                .factor(f64::from(sigma.get()))
                        } else {
                            1.0
                        };
                        let factor = product_q16(&[pose_factor, geometry_factor, normal_factor]);
                        apply_factor_q16(w, factor)
                    };
                    if gating && !element_admitted(mask, points[i], obs.stamp) {
                        continue;
                    }
                    let rel = [c[0] - p[0], c[1] - p[1], c[2] - p[2]];
                    let dist_sq = rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2];
                    if dist_sq > trunc * trunc {
                        continue; // outside the influence ball
                    }
                    // Signed distance to the local tangent plane, positive
                    // on the free side (n is the unit free-side normal).
                    let d = n[0] * rel[0] + n[1] * rel[1] + n[2] * rel[2];
                    if w == 0 {
                        stats.faded_out_voxels = stats.faded_out_voxels.saturating_add(1);
                        continue;
                    }
                    if fuse_at(map, id, vi, d, w, w_max, bit, &self.response) {
                        stats.fused_updates += 1;
                        updated_any = true;
                    }
                }
            }
            if updated_any {
                map.record_observation(id, obs.stamp);
                stats.updated_blocks += 1;
            }
        }
        Ok(())
    }

    /// FreeSpaceRays integration — band-at-the-far-end rule (module docs,
    /// "FreeSpaceRays").
    #[allow(clippy::too_many_arguments)] // spec clarity over bundling
    fn integrate_rays(
        &mut self,
        map: &mut Map,
        obs: &GeometryObs,
        rays: &Buf<RaySegment>,
        uncertainty: &RayUncertainty,
        bit: u8,
        mask: &HullMask,
        stats: &mut IntegrateStats,
    ) -> Result<(), IntegrateError> {
        if obs.validity.len() != rays.len() {
            return Err(IntegrateError::MalformedEvidence {
                what: "validity length != ray count",
            });
        }
        let confidence_active =
            !matches!(self.weight_curves.ray_confidence, ConfidenceCurve::Neutral);
        if confidence_active && uncertainty.confidence.len() != rays.len() {
            return Err(IntegrateError::MalformedEvidence {
                what: "confidence length != ray count",
            });
        }
        let trunc = f64::from(map.truncation_distance());
        let voxel_size = map.voxel_size();
        let half_voxel = f64::from(voxel_size) / 2.0;
        let segments = rays.as_slice();
        let gating = mask_is_gating(mask);

        // ---- Mark phase: band sub-segment AABBs inflated by half a
        // voxel, ray index order.
        self.alloc.clear_marks();
        self.alloc.try_reserve_marks(segments.len())?;
        for (i, segment) in segments.iter().enumerate() {
            if obs.validity.get(i) != Some(true) {
                stats.skipped_invalid += 1;
                continue;
            }
            let Some((o, dir, len)) = ray_geometry(segment) else {
                stats.skipped_degenerate += 1;
                continue;
            };
            if gating && !element_admitted(mask, segment.end(), obs.stamp) {
                stats.excluded_elements += 1;
                continue;
            }
            // Band-only at the far end or the whole observed-free
            // segment when carving — module docs, "FreeSpaceRays".
            let carve = self.response.carve;
            let s_near = if carve { 0.0 } else { (len - trunc).max(0.0) };
            // The inflated sub-segment between `s(ta)` and `s(tb)`,
            // `t ∈ [0, 1]` spanning `s_near ..= len` (exact at both ends).
            let piece = |ta: f64, tb: f64| {
                let sa = s_near + ta * (len - s_near);
                let sb = if tb >= 1.0 {
                    len
                } else {
                    s_near + tb * (len - s_near)
                };
                let a = [o[0] + sa * dir[0], o[1] + sa * dir[1], o[2] + sa * dir[2]];
                let b = [o[0] + sb * dir[0], o[1] + sb * dir[1], o[2] + sb * dir[2]];
                let lo = [
                    a[0].min(b[0]) - half_voxel,
                    a[1].min(b[1]) - half_voxel,
                    a[2].min(b[2]) - half_voxel,
                ];
                let hi = [
                    a[0].max(b[0]) + half_voxel,
                    a[1].max(b[1]) + half_voxel,
                    a[2].max(b[2]) + half_voxel,
                ];
                (lo, hi)
            };
            let marked = if carve {
                self.mark_carved(map, piece)?
            } else {
                let (lo, hi) = piece(0.0, 1.0);
                self.mark_aabb(map, lo, hi)?
            };
            if !marked {
                stats.skipped_degenerate += 1;
            }
        }
        self.compact_marks(map, obs)?;

        // ---- Update phase: sorted blocks, x-fastest voxels, rays in
        // index order per voxel.
        let w_max = self.params.w_max;
        let carve = self.response.carve;
        let pose_active = !matches!(self.weight_curves.pose, LorentzCurve::Neutral);
        let pose_factor = if pose_active {
            self.weight_curves
                .pose
                .factor(self.weight_curves.effective_pose_sigma(
                    frame_pose_sigma(&uncertainty.frame),
                    uncertainty.frame.stamp_std_dev,
                ))
        } else {
            1.0
        };
        for &id in &self.candidates {
            let Some(w) = self.gated_weight(map, id, obs.stamp, stats) else {
                continue; // rejected stale or fully faded — counted
            };
            let mut updated_any = false;
            for linear in 0..VOXELS_PER_BLOCK {
                let Some(vi) = VoxelIndex::from_linear(linear) else {
                    continue; // unreachable: linear < 512 by loop bound
                };
                let c32 = voxel_center(id, vi, voxel_size);
                let Some(w) = masked_weight(gating, mask, c32, obs.stamp, w, stats) else {
                    continue;
                };
                let c = [f64::from(c32[0]), f64::from(c32[1]), f64::from(c32[2])];
                for (i, segment) in segments.iter().enumerate() {
                    if obs.validity.get(i) != Some(true) {
                        continue;
                    }
                    let Some((o, dir, len)) = ray_geometry(segment) else {
                        continue;
                    };
                    if gating && !element_admitted(mask, segment.end(), obs.stamp) {
                        continue;
                    }
                    let rel = [c[0] - o[0], c[1] - o[1], c[2] - o[2]];
                    let s = rel[0] * dir[0] + rel[1] * dir[1] + rel[2] * dir[2];
                    let s_near = if carve { 0.0 } else { (len - trunc).max(0.0) };
                    if s < s_near || s > len {
                        continue; // band-only or full observed
                        // length (carve); never behind the far end
                    }
                    let perp = [
                        rel[0] - s * dir[0],
                        rel[1] - s * dir[1],
                        rel[2] - s * dir[2],
                    ];
                    let r_sq = perp[0] * perp[0] + perp[1] * perp[1] + perp[2] * perp[2];
                    if r_sq > half_voxel * half_voxel {
                        continue; // centre not within half a voxel of the line
                    }
                    // d = L − s ≥ 0: free-side evidence only — a ray can
                    // never create a surface; beyond the band
                    // (carve) the encode clamps d at +trunc.
                    let d = len - s;
                    let w = if pose_active || confidence_active {
                        let confidence_factor = if confidence_active {
                            let Some(confidence) = uncertainty.confidence.as_slice().get(i) else {
                                return Err(IntegrateError::MalformedEvidence {
                                    what: "confidence missing a ray",
                                });
                            };
                            self.weight_curves.ray_confidence.factor(confidence.get())
                        } else {
                            1.0
                        };
                        apply_factor_q16(w, product_q16(&[pose_factor, confidence_factor]))
                    } else {
                        w
                    };
                    if w == 0 {
                        stats.faded_out_voxels = stats.faded_out_voxels.saturating_add(1);
                        continue;
                    }
                    if fuse_at(map, id, vi, d, w, w_max, bit, &self.response) {
                        stats.fused_updates += 1;
                        updated_any = true;
                    }
                }
            }
            if updated_any {
                map.record_observation(id, obs.stamp);
                stats.updated_blocks += 1;
            }
        }
        Ok(())
    }

    /// Marks every block overlapping the world AABB `[lo, hi]`. Returns
    /// `false` (element degenerate, caller counts it) when the AABB is
    /// non-finite, leaves the mark lattice ([`MARK_LATTICE_HALF_BLOCKS`]),
    /// or spans more than
    /// [`MAX_MARK_SPAN_BLOCKS`] blocks along any axis or in total. Bounds are
    /// NOT checked here — [`BlockAllocator::compact`] rejects and counts
    /// out-of-bounds blocks with [`Map::allocate`]'s own acceptance rule.
    ///
    /// [`Map::allocate`]: auga_core::map::Map::allocate
    fn mark_aabb(&mut self, map: &Map, lo: [f64; 3], hi: [f64; 3]) -> Result<bool, AllocError> {
        let edge = f64::from(map.voxel_size()) * f64::from(VOXELS_PER_SIDE);
        let Some((b_lo, b_hi)) = capped_block_aabb(lo, hi, edge) else {
            return Ok(false);
        };
        self.mark_blocks(b_lo, b_hi)?;
        Ok(true)
    }

    /// Marks a carved element — a depth sight-line slab or a free-space ray
    /// — whose AABB over the parameter interval `[ta, tb] ⊆ [0, 1]` along
    /// its length is `aabb(ta, tb)`. Within the total cap the whole AABB is
    /// marked, exactly as [`Self::mark_aabb`]. A longer element is split
    /// into as many equal pieces as its AABB spans blocks along its longest
    /// axis (module docs, "Mark phase"); each piece must pass the
    /// [`Self::mark_aabb`] rule and the pieces together may mark at most
    /// [`MAX_CARVED_MARKS`] blocks. Every piece is checked before any is
    /// marked, so a rejected element marks nothing.
    fn mark_carved(
        &mut self,
        map: &Map,
        aabb: impl Fn(f64, f64) -> ([f64; 3], [f64; 3]),
    ) -> Result<bool, AllocError> {
        let edge = f64::from(map.voxel_size()) * f64::from(VOXELS_PER_SIDE);
        let (lo, hi) = aabb(0.0, 1.0);
        let Some((b_lo, b_hi)) = checked_block_aabb(lo, hi, edge) else {
            return Ok(false);
        };
        let spans = [0, 1, 2].map(|axis| b_hi[axis] - b_lo[axis] + 1);
        if spans.iter().product::<i64>() <= MAX_MARK_SPAN_BLOCKS {
            self.mark_blocks(b_lo, b_hi)?;
            return Ok(true);
        }
        // At most MAX_MARK_SPAN_BLOCKS pieces: each span passed that bound.
        let Ok(pieces) = u32::try_from(spans.into_iter().max().unwrap_or(1)) else {
            return Ok(false);
        };
        let piece = |i: u32| {
            let ta = f64::from(i) / f64::from(pieces);
            let tb = f64::from(i + 1) / f64::from(pieces);
            let (lo, hi) = aabb(ta, tb);
            capped_block_aabb(lo, hi, edge)
        };
        // Validate every piece and the element's mark budget before marking.
        let mut marks = 0_i64;
        for i in 0..pieces {
            let Some((p_lo, p_hi)) = piece(i) else {
                return Ok(false);
            };
            // Each piece holds at most MAX_MARK_SPAN_BLOCKS blocks and there
            // are at most that many pieces, so the sum fits i64.
            marks += (0..3)
                .map(|axis| p_hi[axis] - p_lo[axis] + 1)
                .product::<i64>();
            if marks > MAX_CARVED_MARKS {
                return Ok(false);
            }
        }
        let mark_count = usize::try_from(marks).map_err(|_| AllocError::CapacityOverflow)?;
        self.alloc.try_reserve_marks(mark_count)?;
        for i in 0..pieces {
            if let Some((p_lo, p_hi)) = piece(i) {
                self.mark_blocks_reserved(p_lo, p_hi);
            }
        }
        Ok(true)
    }

    /// Marks every block of a checked block AABB.
    fn mark_blocks(&mut self, b_lo: [i64; 3], b_hi: [i64; 3]) -> Result<(), AllocError> {
        let count = (0..3)
            .try_fold(1_usize, |count, axis| {
                let span = usize::try_from(b_hi[axis] - b_lo[axis] + 1).ok()?;
                count.checked_mul(span)
            })
            .ok_or(AllocError::CapacityOverflow)?;
        self.alloc.try_reserve_marks(count)?;
        self.mark_blocks_reserved(b_lo, b_hi);
        Ok(())
    }

    fn mark_blocks_reserved(&mut self, b_lo: [i64; 3], b_hi: [i64; 3]) {
        for bz in b_lo[2]..=b_hi[2] {
            for by in b_lo[1]..=b_hi[1] {
                for bx in b_lo[0]..=b_hi[0] {
                    #[allow(clippy::cast_possible_truncation)]
                    // mark lattice ⊂ i32, checked in helper
                    self.alloc
                        .push_reserved(BlockId::new(bx as i32, by as i32, bz as i32));
                }
            }
        }
    }
}

/// Converts a finite world AABB into a block AABB inside the mark lattice
/// ([`MARK_LATTICE_HALF_BLOCKS`]) whose span on each axis is at most
/// [`MAX_MARK_SPAN_BLOCKS`] (module docs, "Mark phase"). The lattice check
/// precedes the span subtraction, so extreme but finite coordinates are
/// rejected instead of overflowing.
fn checked_block_aabb(lo: [f64; 3], hi: [f64; 3], edge: f64) -> Option<([i64; 3], [i64; 3])> {
    let mut b_lo = [0_i64; 3];
    let mut b_hi = [0_i64; 3];
    for axis in 0..3 {
        let l = (lo[axis] / edge).floor();
        let h = (hi[axis] / edge).floor();
        if !(l.is_finite() && h.is_finite()) {
            return None;
        }
        // Outside f64→i64-exact range ⇒ far outside i32 anyway.
        if !(-9.0e18..=9.0e18).contains(&l) || !(-9.0e18..=9.0e18).contains(&h) {
            return None;
        }
        #[allow(clippy::cast_possible_truncation)] // range-checked above
        {
            b_lo[axis] = l as i64;
            b_hi[axis] = h as i64;
        }
        // Reject outside the mark lattice before calculating a span.
        let lattice = -MARK_LATTICE_HALF_BLOCKS..MARK_LATTICE_HALF_BLOCKS;
        if !lattice.contains(&b_lo[axis]) || !lattice.contains(&b_hi[axis]) {
            return None;
        }
        let span = b_hi[axis]
            .checked_sub(b_lo[axis])
            .and_then(|delta| delta.checked_add(1))?;
        if span <= 0 || span > MAX_MARK_SPAN_BLOCKS {
            return None;
        }
    }
    Some((b_lo, b_hi))
}

/// [`checked_block_aabb`] that also caps the block total at
/// [`MAX_MARK_SPAN_BLOCKS`], the bound on what one marked AABB may enumerate.
fn capped_block_aabb(lo: [f64; 3], hi: [f64; 3], edge: f64) -> Option<([i64; 3], [i64; 3])> {
    let (b_lo, b_hi) = checked_block_aabb(lo, hi, edge)?;
    let mut total = 1_i64;
    for axis in 0..3 {
        // Spans are 1..=MAX_MARK_SPAN_BLOCKS, so the product fits i64.
        total = total.checked_mul(b_hi[axis] - b_lo[axis] + 1)?;
    }
    (total <= MAX_MARK_SPAN_BLOCKS).then_some((b_lo, b_hi))
}

/// Rejects malformed normals before the mark phase can mutate the map. The
/// GPU host applies the same rule before its mark kernel.
pub(crate) fn validate_normals(
    normals: &[[f32; 3]],
    validity: &ValidityMask,
) -> Result<(), IntegrateError> {
    for (index, normal) in normals.iter().copied().enumerate() {
        if validity.get(index) == Some(true) && !is_unit_normal(normal) {
            return Err(IntegrateError::InvalidNormal { index });
        }
    }
    Ok(())
}

/// Observations must already be in the `World` frame.
fn require_world_frame(frame: &FrameRef) -> Result<(), IntegrateError> {
    if frame.instance == FrameInstance::World {
        Ok(())
    } else {
        Err(IntegrateError::UnsupportedEvidence {
            what: "expected World coordinates at the observation timestamp",
        })
    }
}

/// The depth value at `idx` if the pixel is mask-valid, finite and
/// strictly positive — the one validity rule both the mark and update
/// passes apply, so their acceptance can never diverge.
fn valid_depth(pixels: &[f32], validity: &ValidityMask, idx: usize) -> Option<f64> {
    if validity.get(idx) != Some(true) {
        return None;
    }
    let d = f64::from(*pixels.get(idx)?);
    (d.is_finite() && d > 0.0).then_some(d)
}

/// The world-frame point a `DepthMap` pixel measured: the pixel **centre**
/// ray at the measured range, through the evidence's own view pose.
///
/// The half-pixel offset is deliberate. The per-voxel projective rule maps
/// a voxel centre to the pixel `(⌊u_f⌋, ⌊v_f⌋)`, so the location a pixel
/// speaks about is the centre of that pixel's cone, not its corner; using
/// `(u, v)` would bias every hit by half a pixel toward the image origin.
fn depth_hit_world(
    intrinsics: &Intrinsics,
    view: &Pose<Sensor, World>,
    u: usize,
    v: usize,
    depth: f64,
) -> [f32; 3] {
    #[allow(clippy::cast_precision_loss)] // pixel indices are < 2^24 in practice
    let (uf, vf) = (u as f64 + 0.5, v as f64 + 0.5);
    let x = (uf - intrinsics.cx()) / intrinsics.fx() * depth;
    let y = (vf - intrinsics.cy()) / intrinsics.fy() * depth;
    let p = view.transform_point([x, y, depth]);
    #[allow(clippy::cast_possible_truncation)] // this is an f32 containment test
    [p[0] as f32, p[1] as f32, p[2] as f32]
}

/// Euclidean sensor-origin-to-measured-pixel range using the pixel-centre
/// ray, matching the location convention used by `depth_hit_world`.
/// Squares and one `sqrt` (correctly rounded) rather than `hypot`, whose
/// result depends on the platform's libm.
fn pixel_range(intrinsics: &Intrinsics, u: usize, v: usize, depth: f64) -> f64 {
    #[allow(clippy::cast_precision_loss)] // valid pixel indices fit practical image sizes
    let (uf, vf) = (u as f64 + 0.5, v as f64 + 0.5);
    let x = (uf - intrinsics.cx()) / intrinsics.fx() * depth;
    let y = (vf - intrinsics.cy()) / intrinsics.fy() * depth;
    (x * x + y * y + depth * depth).sqrt()
}

/// Largest translational standard deviation from pose plus calibration
/// covariance; Covariance6 stores translation first, row-major.
fn frame_pose_sigma(uncertainty: &FrameTransformUncertainty) -> f64 {
    let pose = uncertainty.pose_covariance.as_row_major();
    let calibration = uncertainty.calibration_covariance.as_row_major();
    [0, 7, 14]
        .into_iter()
        .map(|index| pose[index] + calibration[index])
        .fold(0.0_f64, f64::max)
        .sqrt()
}

/// Standard deviation along a unit surface normal: `sqrt(nᵀΣn)`.
/// An invalid quadratic form returns NaN, which the conservative curve
/// maps to zero.
fn normal_projected_sigma(covariance: &Covariance3, normal: [f64; 3]) -> f64 {
    let matrix = covariance.as_row_major();
    let mut variance = 0.0;
    for row in 0..3 {
        for col in 0..3 {
            variance += normal[row] * matrix[row * 3 + col] * normal[col];
        }
    }
    if variance.is_finite() && variance >= 0.0 {
        variance.sqrt()
    } else {
        f64::NAN
    }
}

/// Whether `mask` can change any outcome at all: it holds at least one
/// exclusion volume.
///
/// [`HullMask::occupied`](crate::dynamics::HullMask::occupied) is `any()`
/// over the exclusion list, so a mask with none answers `false` at every
/// point and instant — its weight factor is
/// [`RESP_ONE`](crate::response::RESP_ONE) everywhere and
/// `apply_factor_q16(w, RESP_ONE) == w` exactly. Hoisting that one test out
/// of the per-element and per-voxel loops therefore changes no result; it
/// avoids a back-projection per pixel and a fixed-point multiply per voxel
/// when dynamics are disabled. The CPU reference tests use this path.
///
/// **The short-circuit is not "no suppression configured".** A mask can
/// carry [`HullPolicyParams::SUPPRESS`](crate::dynamics::HullPolicyParams::SUPPRESS)
/// and *no* volumes — that is exactly what `GapPolicy::DropCoverage` emits
/// over a refused window — and such a mask's spatial check admits every
/// element. `integrate_masked` separately suppresses the whole observation
/// by its reported window. `tests/exclusion.rs` covers both rules.
fn mask_is_gating(mask: &HullMask) -> bool {
    !mask.exclusions().is_empty()
}

/// Whether an element is refused: exactly when the mask's Q0.16 weight factor at
/// `(p, stamp)` is
/// `0` — full suppression, the strength
/// [`HullPolicyParams::SUPPRESS`](crate::dynamics::HullPolicyParams::SUPPRESS)
/// configures.
///
/// Called from **both** the mark and the update pass of every evidence kind
/// — the same discipline `valid_depth` follows, so the two passes'
/// acceptance cannot diverge.
fn element_admitted(mask: &HullMask, p: [f32; 3], stamp: Timestamp) -> bool {
    mask.weight_factor_q16(p, stamp) != 0
}

fn masked_weight(
    gating: bool,
    mask: &HullMask,
    centre: [f32; 3],
    stamp: Timestamp,
    w: u16,
    stats: &mut IntegrateStats,
) -> Option<u16> {
    if !gating {
        return Some(w); // see `gating` in the module docs
    }
    let w_eff = apply_factor_q16(w, mask.weight_factor_q16(centre, stamp));
    if w_eff == 0 {
        stats.suppressed_voxels += 1;
        return None;
    }
    Some(w_eff)
}

/// All-finite check returning the point as `f64`.
fn finite3(p: [f32; 3]) -> Option<[f64; 3]> {
    if p.iter().all(|v| v.is_finite()) {
        Some([f64::from(p[0]), f64::from(p[1]), f64::from(p[2])])
    } else {
        None
    }
}

/// Origin, unit direction and length of a segment; `None` for degenerate
/// (zero-length or numerically non-finite) rays — skipped and counted.
fn ray_geometry(seg: &RaySegment) -> Option<([f64; 3], [f64; 3], f64)> {
    let o = finite3(seg.origin())?;
    let e = finite3(seg.end())?;
    let d = [e[0] - o[0], e[1] - o[1], e[2] - o[2]];
    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if !(len.is_finite() && len > 0.0) {
        return None;
    }
    Some((o, [d[0] / len, d[1] / len, d[2] / len], len))
}

/// Encodes `d` (metres, `f64` → `f32` → fixed) and applies
/// [`fuse_voxel_response`] at `(id, vi)` — `w` is the effective
/// weight after applying the block response, `response` supplies the contradiction-decay rule
/// (bit-identical to plain [`fuse_voxel`] under
/// [`ResponseParams::NEUTRAL`]). Returns `false` when the block is not
/// allocated (its mark was rejected out of bounds — the voxel is
/// untouched, the rejection already counted) or the encode fails
/// (unreachable for the finite `d` every caller passes; skipped
/// defensively, never panics).
#[allow(clippy::cast_possible_truncation)] // f64→f32 rounding is part of the documented encode spec
#[allow(clippy::too_many_arguments)] // spec clarity over bundling
fn fuse_at(
    map: &mut Map,
    id: BlockId,
    vi: VoxelIndex,
    d: f64,
    w: u16,
    w_max: u16,
    bit: u8,
    response: &ResponseParams,
) -> bool {
    let Some(d_fixed) = sdf_to_fixed(d as f32, map.truncation_distance()) else {
        return false;
    };
    let Some(block) = map.block_mut(id) else {
        return false;
    };
    let fused = fuse_voxel_response(block.voxel(vi), d_fixed, w, w_max, bit, response);
    block.set_voxel(vi, fused);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suppression_preflight_checks_only_active_uncertainty_buffers() {
        use crate::dynamics::{SubStepPlan, UncoveredReason, UncoveredWindow};
        use auga_core::{BodyId, Covariance6, PositiveFinite};

        let stamp = Timestamp::from_nanos(1);
        let plan = SubStepPlan::new(stamp, stamp, Duration::from_nanos(1), 1);
        let mask = HullMask::new(
            &plan,
            vec![],
            vec![UncoveredWindow {
                body: BodyId::new(1),
                from: stamp,
                until: stamp,
                reason: UncoveredReason::PoseGap,
            }],
            vec![],
            0,
        );
        let covariance = Covariance6::from_row_major([0.0; 36]).expect("zero covariance");
        let frame_uncertainty = FrameTransformUncertainty {
            pose_covariance: covariance,
            calibration_covariance: covariance,
            stamp_std_dev: PositiveFinite::new(1e-6).expect("positive stamp"),
        };
        let normal_curves = WeightCurves {
            normal_angle: LorentzCurve::Scale(PositiveFinite::new(0.5).expect("scale")),
            ..WeightCurves::NEUTRAL
        };
        let confidence_curves = WeightCurves {
            ray_confidence: ConfidenceCurve::Linear,
            ..WeightCurves::NEUTRAL
        };
        for (evidence, curves, unrelated_curves, what) in [
            (
                GeometryEvidence::OrientedSurfacePoints {
                    xyz: Buf::from_vec(vec![[0.35; 3]]),
                    normals: Buf::from_vec(vec![[0.0, 0.0, 1.0]]),
                    frame: FrameRef {
                        instance: FrameInstance::World,
                    },
                    uncertainty: OrientedPointUncertainty {
                        position_covariance: Buf::from_vec(vec![]),
                        normal_angular_std_dev: Buf::from_vec(vec![]),
                        frame: frame_uncertainty,
                    },
                },
                normal_curves,
                confidence_curves,
                "normal angular uncertainty length != point count",
            ),
            (
                GeometryEvidence::FreeSpaceRays {
                    rays: Buf::from_vec(vec![RaySegment::new([0.0; 3], [1.0; 3]).expect("finite")]),
                    frame: FrameRef {
                        instance: FrameInstance::World,
                    },
                    uncertainty: RayUncertainty {
                        confidence: Buf::from_vec(vec![]),
                        frame: frame_uncertainty,
                    },
                },
                confidence_curves,
                normal_curves,
                "confidence length != ray count",
            ),
        ] {
            let obs = GeometryObs {
                provider: ProviderId::new(0),
                stamp,
                evidence,
                validity: ValidityMask::from_bools(&[true]),
            };
            let mut map = Map::new(auga_core::map::MapParams {
                voxel_size: 0.1,
                truncation_voxels: 2.0,
                block_capacity: 32,
                bounds: None,
            })
            .expect("valid map");
            let before = map.state_hash();
            for active_curves in [WeightCurves::NEUTRAL, unrelated_curves, curves] {
                let mut cpu = CpuIntegrator::new(IntegratorParams {
                    w_max: 64,
                    w_provider: 13,
                })
                .expect("valid params")
                .with_weight_curves(active_curves);
                let result = cpu.integrate_masked(&mut map, &obs, &mask);
                if active_curves == curves {
                    assert_eq!(result, Err(IntegrateError::MalformedEvidence { what }));
                } else {
                    assert_eq!(result.expect("suppressed").suppressed_observations, 1);
                }
                assert_eq!(map.state_hash(), before);
                assert!(map.is_empty());
            }
        }
    }

    #[test]
    fn pixel_count_rejects_overflow() {
        assert_eq!(checked_pixel_count(usize::MAX, 2), None);
    }

    #[test]
    fn rounding_is_half_away_from_zero() {
        assert_eq!(div_round_half_away(3, 2), 2); // 1.5 → 2
        assert_eq!(div_round_half_away(-3, 2), -2); // −1.5 → −2
        assert_eq!(div_round_half_away(5, 4), 1); // 1.25 → 1
        assert_eq!(div_round_half_away(7, 4), 2); // 1.75 → 2
        assert_eq!(div_round_half_away(-5, 4), -1);
        assert_eq!(div_round_half_away(-7, 4), -2);
        assert_eq!(div_round_half_away(0, 7), 0);
    }

    #[test]
    fn source_bit_is_identity_and_bounded() {
        for id in 0..=MAX_PROVIDER_BIT {
            assert_eq!(source_bit(ProviderId::new(id)), Some(1 << id));
        }
        assert_eq!(source_bit(ProviderId::new(8)), None);
        assert_eq!(source_bit(ProviderId::new(u32::MAX)), None);
    }

    #[test]
    fn zero_weight_update_is_a_documented_noop() {
        let prev = Voxel {
            sdf: 123,
            weight: 4,
            m2: 5,
            rgb: [1, 2, 3],
            sources: 0b10,
        };
        assert_eq!(fuse_voxel(prev, 32767, 0, 64, 0b1), prev);
    }

    #[test]
    fn degenerate_ray_is_rejected() {
        let seg = RaySegment::new([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]).expect("finite");
        assert!(ray_geometry(&seg).is_none());
    }

    #[test]
    fn invalid_normals_are_rejected_before_integration() {
        let validity = ValidityMask::try_from_fn(2, |_| true).expect("small mask");
        assert_eq!(
            validate_normals(&[[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]], &validity),
            Err(IntegrateError::InvalidNormal { index: 1 })
        );
    }

    #[test]
    fn carved_elements_are_marked_piecewise_within_their_budget() {
        let mut cpu = CpuIntegrator::new(IntegratorParams {
            w_max: 64,
            w_provider: 1,
        })
        .expect("valid params");
        // Block edge 1 m. Both elements run 1000 m along x, so their AABBs
        // exceed the total cap and are split into 1001 pieces.
        let map = Map::new(auga_core::map::MapParams {
            voxel_size: 0.125,
            truncation_voxels: 4.0,
            block_capacity: 16,
            bounds: None,
        })
        .expect("valid map");
        let thin = |ta: f64, tb: f64| ([ta * 1000.0, 0.0, 0.0], [tb * 1000.0, 0.5, 0.5]);
        assert!(cpu.mark_carved(&map, thin).expect("reserve marks"));
        let marked = cpu.alloc.marks().len();
        assert!(
            (1001..=2002).contains(&marked),
            "a thin element marks its length, got {marked}"
        );
        // 10 × 10 blocks across: about 1001 × 150 marks, over the budget.
        let wide = |ta: f64, tb: f64| ([ta * 1000.0, 0.0, 0.0], [tb * 1000.0, 9.5, 9.5]);
        assert!(!cpu.mark_carved(&map, wide).expect("reserve marks"));
        assert_eq!(
            cpu.alloc.marks().len(),
            marked,
            "a rejected element marks nothing"
        );
    }

    #[test]
    fn block_aabb_checks_subtraction_and_mark_bounds() {
        assert!(checked_block_aabb([-9.0e18, 0.0, 0.0], [9.0e18, 0.0, 0.0], 1.0).is_none());
        // `checked_block_aabb` bounds each axis; `capped_block_aabb` also
        // bounds the total: 11³ = 1331 blocks pass the first only.
        assert_eq!(
            checked_block_aabb([0.0; 3], [10.0, 10.0, 10.0], 1.0),
            Some(([0; 3], [10; 3]))
        );
        assert!(capped_block_aabb([0.0; 3], [10.0, 10.0, 10.0], 1.0).is_none());
        assert_eq!(
            capped_block_aabb([0.0; 3], [9.0, 9.0, 9.0], 1.0),
            Some(([0; 3], [9; 3]))
        );
        assert!(capped_block_aabb([-9.0e18, 0.0, 0.0], [9.0e18, 0.0, 0.0], 1.0).is_none());
        assert!(checked_block_aabb([0.0; 3], [1024.0, 0.0, 0.0], 1.0).is_none());
        assert!(checked_block_aabb([0.0; 3], [0.0, 0.0, 1024.0], 1.0).is_none());
        assert!(checked_block_aabb([0.0; 3], [9.0, 9.0, 9.0], 1.0).is_some());
        assert_eq!(
            checked_block_aabb([0.0; 3], [1023.0, 0.0, 0.0], 1.0),
            Some(([0, 0, 0], [1023, 0, 0]))
        );
    }

    #[test]
    #[allow(clippy::cast_precision_loss)] // 2¹⁹ and 2²² are exact in f64
    fn block_aabb_stays_inside_the_mark_lattice() {
        let half = MARK_LATTICE_HALF_BLOCKS;
        let last = half as f64 - 0.5; // inside block 2¹⁹ − 1 at edge 1
        let first = -(half as f64) + 0.5; // inside block −2¹⁹
        for axis in 0..3 {
            let at = |c: f64| {
                let mut p = [0.5; 3];
                p[axis] = c;
                checked_block_aabb(p, p, 1.0).map(|(lo, _)| lo[axis])
            };
            assert_eq!(at(last), Some(half - 1));
            assert_eq!(at(last + 1.0), None);
            assert_eq!(at(first), Some(-half));
            assert_eq!(at(first - 1.0), None);
        }
        // An AABB straddling the edge is rejected whole.
        assert!(checked_block_aabb([last, 0.5, 0.5], [last + 1.0, 0.5, 0.5], 1.0).is_none());

        // Why the edge is there: every voxel of an accepted block has an
        // `f32` centre at least a quarter voxel inside its own voxel, for any
        // normal voxel size; far beyond it the centre lands on a voxel face.
        let side = i32::try_from(VOXELS_PER_SIDE).expect("8");
        let edge_blocks = [
            (i32::try_from(half - 1).expect("2¹⁹ − 1"), side - 1),
            (i32::try_from(-half).expect("−2¹⁹"), 0),
        ];
        for voxel_size in [0.01_f32, 0.025, 0.05, 1.0, 3.7] {
            let v = f64::from(voxel_size);
            for (block, index) in edge_blocks {
                let id = BlockId::new(block, 0, 0);
                let vi =
                    VoxelIndex::new(u8::try_from(index).expect("0..8"), 0, 0).expect("in block");
                let g = f64::from(block) * f64::from(side) + f64::from(index);
                let c = f64::from(voxel_center(id, vi, voxel_size)[0]);
                assert!(
                    c >= (g + 0.25) * v && c <= (g + 0.75) * v,
                    "voxel {g} at {voxel_size} m: centre {c}"
                );
            }
        }
        let beyond = BlockId::new(1 << 21, 0, 0); // voxel 2²⁴ + 3, centre 2²⁴ + 3.5
        let vi = VoxelIndex::new(3, 0, 0).expect("in block");
        assert_eq!(
            voxel_center(beyond, vi, 1.0)[0],
            16_777_220.0,
            "on the voxel's upper face"
        );
    }
}
