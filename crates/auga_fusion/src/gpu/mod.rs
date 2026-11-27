//! Optional CubeCL backend for the CPU integrator's observation contract.
//!
//! `GpuIntegrator::integrate_masked` accepts [`crate::dynamics::HullMask`].
//! Before upload or launch, it suppresses observations stamped inside an
//! uncovered window, using the first matching reason and the CPU's evidence
//! validation order. `DynamicsMask` cannot carry this report.
//!
//! A zero factor rejects a depth pixel's pixel-centre world hit, a point's
//! coordinate, or a ray's far endpoint. At voxel centres, the GPU applies the
//! CPU's Q0.16 formula `(w * factor + 32768) / 65536` once over the union of
//! boxes; a rounded weight of zero skips the voxel. Counters use
//! [`crate::cpu::IntegrateStats`]. Exact host timestamps select active
//! intervals. [`layout::MaskUpload`] documents the bounded, fallibly reserved
//! upload and its typed refusal.
//!
//! Exclusion faces are closed, with no epsilon or enlargement. CPU depth hits
//! are computed in f64 and rounded to f32; GPU hits use f32. Geometry near a
//! face can therefore classify differently (Class B). Points, ray endpoints,
//! and box coordinates upload their original f32 bits. Parity fixtures keep
//! locations at least `1e-5` m from each face; this clearance protects only
//! the fixture. A separate exact-face fixture requires zero tolerance for an
//! exactly representable hit and its adjacent f32 values.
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
//! The backend uses cubecl 0.10 with wgpu (WGSL, for example over
//! Vulkan). CUDA and HIP stay out of dependency resolution
//! (`default-features = false`). A direct `wgpu = "29"` dependency provides a
//! fallible device probe. CPU-only CI reaches the probe, so it must not panic.
//!
//! # SHADER_INT64
//!
//! [`crate::cpu::fuse_voxel`] uses `i64` arithmetic (numerator up to 2³³,
//! m2 product up to 2⁵⁷). The kernels use the same arithmetic and require the
//! `SHADER_INT64` adapter feature, checked by
//! [`GpuContext::new`](device::GpuContext::new). Without it, construction
//! returns [`GpuError::Unavailable`](device::GpuError). This preserves the
//! CPU's exact integer law without a separate 32-bit limb implementation and
//! proof. Metal/macOS, most GL/GLES, and older mobile Vulkan adapters lack
//! native 64-bit integers; the selected Vulkan adapter
//! supports them. Supporting other adapters requires the limb proof.
//!
//! ## cubecl 0.10 WGSL i64 select defect
//!
//! On a tested Vulkan backend, an i64-valued `if`/`else` expression selects the
//! false branch even when its condition is true. The issue is observed in
//! cubecl-wgpu-0.10.0 `src/compiler/wgsl/base.rs`; naga's 64-bit bitcast
//! limitations may be involved. Device checks confirm bare i64 compare, add,
//! subtract, multiply, divide, shift-right, xor, and clamp work. Kernels avoid
//! i64 selects: rounding uses branchless sign handling
//! (`m = n >> 63; adj = (d ^ m) - m`), and packing multiplies by powers of two
//! instead of using unverified left shifts. `device_i64_conformance` compares
//! this operation set with the CPU reference and fails on a mismatch.
//!
//! # Autotuning
//!
//! The direct `#[cube(launch)]` path in cubecl 0.10 does not autotune. It
//! calls `KernelLauncher::launch` and `ComputeClient::launch` without a tuner,
//! so kernel selection is fixed by the source and uses no tuning cache.
//!
//! # Structure
//!
//! **Parallel over voxels, sequential over observations.** Each thread owns
//! one voxel quad (four x-fastest voxels), the smallest group whose fields
//! tile whole `u32` words. Only that thread writes its words, so result
//! writes need no atomics. It applies points and rays in buffer order, matching
//! the CPU. Each voxel update depends only on `(centre, observation)`, so
//! scheduling cannot change results ([`crate::cpu`]).
//!
//! **Block allocation stays on the host.** A device kernel writes one
//! conservative world AABB per element to a fixed-slot buffer. The host reads
//! it back, enumerates blocks with the CPU's `f64` floor-to-lattice rules and
//! [`crate::cpu::MAX_MARK_SPAN_BLOCKS`], then calls
//! [`BlockAllocator::mark_ids`](crate::alloc::BlockAllocator::mark_ids) and
//! [`BlockAllocator::compact`](crate::alloc::BlockAllocator::compact). This
//! avoids atomic appends and device-side allocation.
//!
//! # CPU/GPU parity tolerances
//!
//! All *integer* arithmetic (the fixed-point law) is textually identical
//! and bit-exact. Divergence enters only through geometry: the CPU
//! computes it in `f64`, the kernel in `f32`. Two classes:
//!
//! **Class B: boundary voxels counted separately from numerical error.** Every
//! acceptance decision — band test `|d| ≤ trunc`, pixel `floor`, `z > 0`,
//! influence-ball and ray-window tests, mark-AABB block enumeration — is
//! a threshold on a float; an element/voxel within the f32/f64 gap of a
//! threshold can deterministically flip. Such flips change *which*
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
//!   `e* = E0 + (W_max + w)/w` — [`parity_sdf_tol_lsb`]; for the documented
//!   reference configuration (`w = 1`, `W_max = 64`) that is **67 lsb ≈
//!   0.20 % of the truncation band**.
//! - The m2 increment inherits `|Δ(r0·r1)| ≤ 65534·(2·E0 + e*)`, so per
//!   update `Δinc ≤ ⌈w·65534·(2E0+e*)·256/32767²⌉ + 1` and after `n`
//!   updates `Δm2 ≤ n·Δinc` — [`parity_m2_tol_lsb`]; documented
//!   reference configuration, `n = 8`: **24 lsb of Q8.8 ≈ 0.094 band²**.
//! - `weight` and `sources` must match **exactly** in Class A (they are
//!   the class membership test), and a voxel whose per-update `d_fixed`
//!   streams happen to agree exactly is **bit-exact end to end** — the
//!   integer updates remain bit-exact when both backends accept the same input.
//!
//! These worst-case analytical bounds are conservative. Two runs with the same input and device
//! must also produce bit-identical GPU output.
//!
//! # Weight model, provider bits, rejected evidence
//!
//! Identical to [`crate::cpu`] at this phase: `w = w_provider` only,
//! provider bit = raw id (`> 7` rejected), `Normals` and non-`World`
//! frames follow the CPU backend's unsupported-evidence rules. `rgb` is untouched —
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
/// // Documented reference configuration (w = 1, w_max = 64): 2 + 65 = 67 lsb.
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
/// // Documented reference configuration, 8 updates per voxel: 3 · 8 = 24 lsb.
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
