//! The CubeCL GPU integrator — the first
//! tier-2 backend, specified by and compared against the tier-1
//! [`CpuIntegrator`](crate::cpu::CpuIntegrator).
//!
//! `GpuIntegrator::integrate_masked` takes the richer [`crate::dynamics::HullMask`].
//! An observation stamped inclusively in an uncovered window is suppressed
//! on the host, with the first matching reason and the CPU neutral-response
//! evidence-validation order, before any upload or launch. The frozen
//! `DynamicsMask` cannot carry this report.
//!
//! In both mark and update passes, a zero mask factor rejects a depth
//! pixel's measured **pixel-centre world hit**, a point's coordinate, or a
//! ray's **far endpoint**. Admitted elements cannot update voxel centres
//! whose attenuated weight rounds to zero. Other weights use the CPU's
//! `(w * factor + 32768) / 65536` Q0.16 arithmetic, applied once over the
//! union, even where boxes overlap. Counters use [`crate::cpu::IntegrateStats`].
//! Active intervals are selected with exact host timestamps; the bounded,
//! fallibly reserved upload and typed refusal are documented in [`layout::MaskUpload`].
//!
//! Spatial faces are closed, without an epsilon or enlargement. CPU depth
//! hits are computed in f64 then rounded to f32 for containment; GPU hits
//! are computed in f32. At a face these may classify differently (Class B),
//! as may voxel centres through the existing geometry chain. Points, ray
//! endpoints and box coordinates upload their original f32 bits. Parity
//! fixtures keep measured locations at least `1e-5` m from each face; this
//! clearance guards the fixture, never changes containment or the existing
//! sdf/m2 tolerances. A separate exact-face fixture requires zero tolerance
//! for an exactly representable hit, plus its adjacent f32 values.
//!
//! # What is compiled when
//!
//! - [`layout`] and [`geom`] are **always compiled** (no GPU dependency):
//!   the device byte layout, packing functions, and launch-geometry index
//!   math are pure CPU code, unit-tested without a device.
//! - [`device`] (kernels, [`GpuContext`](device::GpuContext), and
//!   [`GpuIntegrator`](device::GpuIntegrator)) compiles only with the
//!   `gpu` feature, which is off by default.
//!
//! # Runtime choice
//!
//! A direct, version-matched `wgpu = "29"` dependency exists solely for
//! the fallible device probe: cubecl-wgpu 0.10's own init path
//! (`request_adapter_with_preference`, cubecl-wgpu-0.10.0
//! `src/runtime.rs`) panics when no adapter exists, while
//! `wgpu::Instance::request_adapter` is fallible — the probe must never
//! panic because CPU-only CI reaches it.
//!
//! # SHADER_INT64
//!
//! This integrator requires native 64-bit integer support. Adapters without it cannot run this backend; supporting them requires a 32-bit limb implementation and an exactness proof.
//!
//! ## Known cubecl-0.10/WGSL defect worked around (regression-pinned)
//!
//! On the 0.10 WGSL path an **`i64`-valued `if`/`else` expression (select) is miscompiled** (the false branch is taken although the same condition, evaluated to a scalar, is true; naga's 64-bit "weird limitations" bitcast workarounds are implicated — cubecl-wgpu-0.10.0 `src/compiler/wgsl/base.rs`). Bare i64 compare/add/sub/mul/div/shift-right/xor/clamp are correct (device-verified). The port therefore never writes an i64-valued select: sign handling in the rounding helper is **branchless** (`m = n >> 63; adj = (d ^ m) - m`), and packing uses multiplication by power-of-two constants instead of unverified left shifts. The gated test `device_i64_conformance` pins exactly this op set against the CPU reference and fails loudly if a runtime upgrade changes semantics.
//!
//! # Autotune and the golden path
//!
//! Nothing needs disabling — **the direct launch path cannot reach
//! autotune by construction** in cubecl 0.10. Autotune lives in
//! `cubecl-runtime`'s `tune` module (`LocalTuner`/`TunableSet`,
//! cubecl-runtime-0.10.0 `src/tune/`) and is engaged only by explicitly
//! constructed tunable sets (as cubecl-matmul/reduce do). The
//! `#[cube(launch)]`-generated path used here — generated `launch` →
//! `KernelLauncher::launch` → `ComputeClient::launch` — contains no
//! reference to the tuner (verified by inspection of cubecl-core 0.10.0
//! and cubecl-wgpu 0.10.0: neither names `Tuner`/`autotune` outside the
//! tune module itself). Kernel selection is therefore static per source:
//! no measured-performance variant choice, no tuning cache, nothing
//! machine-state-dependent in kernel identity. This keeps kernel identity independent of measured performance and machine state.
//!
//! # Structure
//!
//! **Parallel over voxels, sequential over observations.** Each device
//! thread owns one *voxel quad* (4 consecutive x-fastest voxels — the
//! smallest ownership unit whose bytes tile every field array into whole
//! `u32` words, see [`layout`]); it alone writes those voxels' words, so
//! there are **no write collisions and no atomics of any kind on the
//! result path**. Within one voxel, elements (points/rays) apply
//! sequentially in buffer index order — the same order the CPU spec
//! fixes. Across voxels the update is a pure function of
//! `(centre, observation)` (voxel-centric traversal rules of
//! [`crate::cpu`]), so thread scheduling cannot affect the result.
//!
//! **Block allocation stays host-side two-phase**: a device mark
//! kernel computes each element's conservative world AABB into a
//! fixed-slot device buffer (one slot per element — no atomic append, no
//! order dependence); the host reads it back, enumerates blocks exactly
//! like the CPU mark pass (same `f64` floor-to-lattice code shape, same
//! [`crate::cpu::MAX_MARK_SPAN_BLOCKS`] degeneracy rule), feeds them
//! through [`BlockAllocator::mark_ids`](crate::alloc::BlockAllocator::mark_ids)
//! and runs the same
//! [`BlockAllocator::compact`](crate::alloc::BlockAllocator::compact).
//! No device-side allocation exists.
//!
//! The CPU update pass visits every pre-compact-marked candidate —
//! including out-of-bounds blocks compact rejected — and skips the
//! unallocated ones via `Map::block_mut` returning `None`, with no count
//! and no metadata effect. The GPU integrator **filters identically**: the
//! candidate snapshot (sorted, deduplicated, bounds-rejections already
//! counted by compact) is filtered by exactly the same predicate —
//! `Map::block(id).is_some()` — at buffer-assembly time, before upload.
//! A visited-and-skipped block updates nothing and records nothing on the
//! CPU; a filtered-out block uploads nothing and records nothing here.
//! The two are observationally identical on every output (map state,
//! stats, metadata); this is the "or filter identically" option of the
//! note, chosen and stated.
//!
//! All *integer* arithmetic (the fixed-point law) is textually identical
//! and bit-exact. Divergence enters only through geometry: the CPU
//! computes it in `f64`, the kernel in `f32`. Two classes of result follow. A threshold
//! decision can flip between the backends, and such a flip changes *which*
//! updates a voxel receives; comparing their values numerically is
//! meaningless. Classifier: a voxel (or block) is Class B iff the two
//! backends disagree on **existence, `weight` or `sources`** — the
//! integer visitation record.
//!
//! **Class A — agree-visited voxels (toleranced).** Both backends applied
//! the same update sequence; only the encoded `d_fixed` streams can
//! differ. Derivation:
//! - Geometry chain (centre, transform, projection, dot products) has
//!   relative error ≤ k·2⁻²⁴ with chain length k ≲ 512 conservatively;
//!   after encode (`round(clamp(d/trunc,±1)·32767)`, ties away on both
//!   sides) the per-update divergence is
//!   `E0 ≤ 1 + ⌈32767·k·2⁻²⁴⌉ =` [`ENCODE_DIVERGENCE_LSB`]` = 2` lsb.
//! - The mean update contracts: with stored error `e` and encode error
//!   `E0`, `e' ≤ (W·e + w·E0)/(W + w) + 1` (the `+1` bounds the rounding
//!   disagreement of half-away division on numerators differing by less
//!   than one denominator). Its fixed point at `W = W_max` is
//!   `e* = E0 + (W_max + w)/w` — [`parity_sdf_tol_lsb`]; for the golden
//!   configuration (`w = 1`, `W_max = 64`) that is **67 lsb ≈ 0.20 % of
//!   the truncation band**.
//! - The m2 increment inherits `|Δ(r0·r1)| ≤ 65534·(2·E0 + e*)`, so per
//!   update `Δinc ≤ ⌈w·65534·(2E0+e*)·256/32767²⌉ + 1` and after `n`
//!   updates `Δm2 ≤ n·Δinc` — [`parity_m2_tol_lsb`]; golden
//!   configuration, `n = 8`: **24 lsb of Q8.8 ≈ 0.094 band²**.
//! - `weight` and `sources` must match **exactly** in Class A (they are
//!   the class membership test), and a voxel whose per-update `d_fixed`
//!   streams happen to agree exactly is **bit-exact end to end** — the
//!   integer updates are bit-exact once both backends accept the input.
//!
//! # Weight model, provider bits, rejected evidence
//!
//! Identical to [`crate::cpu`] at this phase: `w = w_provider` only,
//! provider bit = raw id (`> 7` rejected), `Normals` and non-`World`
//! frames rejected with the same honesty rationale. `rgb` is untouched —
//! the kernel never writes rgb words.

pub mod geom;
pub mod layout;

#[cfg(any(feature = "gpu", test))]
mod preflight;

#[cfg(test)]
mod test_support;

#[cfg(feature = "gpu")]
pub mod device;

/// Worst-case per-update divergence of the encoded `d_fixed` between the
/// `f64` (CPU) and `f32` (GPU) geometry paths, in sdf lsb — the `E0` of
/// the tolerance derivation in the [module docs](self).
pub const ENCODE_DIVERGENCE_LSB: i64 = 2;

/// Class-A steady-state tolerance for `|sdf_gpu − sdf_cpu|`, in sdf lsb:
/// `E0 + (w_max + w)/w` (derivation in the [module docs](self)).
///
/// ```
/// // Golden configuration (w = 1, w_max = 64): 2 + 65 = 67 lsb.
/// assert_eq!(auga_fusion::gpu::parity_sdf_tol_lsb(64, 1), 67);
/// ```
#[must_use]
pub fn parity_sdf_tol_lsb(w_max: u16, w_provider: u16) -> i64 {
    let w = i64::from(w_provider.max(1));
    ENCODE_DIVERGENCE_LSB + (i64::from(w_max) + w + (w - 1)) / w
}

/// Class-A tolerance for `|m2_gpu − m2_cpu|` after `updates` agreed
/// updates, in Q8.8 lsb (derivation in the [module docs](self)).
///
/// ```
/// // Golden configuration, 8 updates per voxel: 3 · 8 = 24 lsb.
/// assert_eq!(auga_fusion::gpu::parity_m2_tol_lsb(64, 1, 8), 24);
/// ```
#[must_use]
pub fn parity_m2_tol_lsb(w_max: u16, w_provider: u16, updates: u64) -> i64 {
    let e_star = parity_sdf_tol_lsb(w_max, w_provider);
    let dr = 65534 * (2 * ENCODE_DIVERGENCE_LSB + e_star);
    let num = i64::from(w_provider) * dr * 256;
    let den = 32767_i64 * 32767;
    let per_update = (num + den - 1) / den + 1;
    per_update.saturating_mul(i64::try_from(updates).unwrap_or(i64::MAX))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tolerance_helpers_match_the_documented_golden_numbers() {
        assert_eq!(parity_sdf_tol_lsb(64, 1), 67);
        assert_eq!(parity_m2_tol_lsb(64, 1, 8), 24);
        // Larger provider weight tightens the sdf bound (contraction is
        // faster), never loosens it.
        assert!(parity_sdf_tol_lsb(64, 4) < parity_sdf_tol_lsb(64, 1));
        // Zero updates ⇒ zero m2 divergence.
        assert_eq!(parity_m2_tol_lsb(64, 1, 0), 0);
    }
}
