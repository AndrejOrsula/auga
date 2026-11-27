//! Compiled only with the `gpu` feature.
//!
//! Everything numerical here implements the contract stated in the
//! [`gpu` module docs](super): the integer fusion law is the verbatim
//! `i64` arithmetic of [`crate::cpu::fuse_voxel`] (bit-exact by
//! construction, `SHADER_INT64` required); geometry runs in `f32` with the
//! Class-A/Class-B parity consequences derived there; iteration is
//! parallel over voxels (one thread per voxel quad, exclusive word
//! ownership, no atomics anywhere) and sequential over observations and
//! over elements within a voxel; block allocation is host-side two-phase
//! through [`BlockAllocator`] via the documented `mark_ids` seam.
//!
//! Safety: this crate keeps `#![forbid(unsafe_code)]`. Launch arguments
//! are built through cubecl 0.10's safe surface —
//! [`TensorBinding`] has public fields and
//! a safe `into_array_arg` — with the length invariant discharged by
//! construction: every binding's length is the element count of the very
//! buffer uploaded two lines above it.

use core::marker::PhantomData;

use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::wgpu::{WgpuDevice, WgpuRuntime};

use auga_core::map::{BlockId, Map, VOXELS_PER_BLOCK, VOXELS_PER_SIDE};
use auga_core::{
    Buf, Frame, FrameInstance, FrameRef, GeometryEvidence, GeometryObs, Intrinsics, Pose,
    RaySegment, Sensor, ValidityMask, World,
};

use crate::alloc::BlockAllocator;
use crate::cpu::{
    IntegrateError, IntegrateStats, IntegratorParams, MARK_LATTICE_HALF_BLOCKS,
    MAX_MARK_SPAN_BLOCKS, source_bit, validate_normals,
};
use crate::dynamics::HullMask;
use crate::gpu::{geom, layout};

// Errors

/// A failure of the GPU integrator. Everything is checked — no panics on
/// any reachable path.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum GpuError {
    /// No usable device: adapter absent or missing `SHADER_INT64` (the
    /// recorded requirement — [`gpu` module docs](crate::gpu)). Tests use
    /// this variant to SKIP with a printed reason on CPU-only machines.
    #[error("gpu unavailable: {reason}")]
    Unavailable {
        /// Why the device is unusable.
        reason: String,
    },
    /// A device operation (readback) failed after launch.
    #[error("gpu device error: {what}")]
    Device {
        /// The server error, stringified.
        what: String,
    },
    /// The same validation failures the CPU integrator reports.
    ///
    /// Displayed as the wrapped error's own text, with that error as
    /// `source()` — deliberately not `#[error(transparent)]`, which would
    /// forward `source()` to the wrapped error's source instead.
    #[error("{0}")]
    Integrate(#[from] IntegrateError),
    /// The dynamics mask exceeds the upload bound or its reservation failed.
    #[error("{0}")]
    Mask(#[from] layout::MaskUploadError),
    /// A launch count or flattened buffer length exceeds the kernels' u32 indices.
    #[error("GPU launch too large for {what}: {len} exceeds u32::MAX")]
    LaunchTooLarge {
        /// The count or indexed buffer that cannot be represented.
        what: &'static str,
        /// The requested element or word count.
        len: usize,
    },
    /// A host-side GPU input, staging, or readback allocation failed or its
    /// required size overflowed.
    #[error("GPU host allocation failed for {what}")]
    Allocation {
        /// The input-sized buffer or size calculation that failed.
        what: &'static str,
    },
}

impl From<auga_core::map::MapError> for GpuError {
    fn from(e: auga_core::map::MapError) -> Self {
        Self::Integrate(IntegrateError::Map(e))
    }
}

/// Maps byte-layout reservation failures to the general GPU host allocation
/// error while preserving the affected buffer name.
impl From<layout::LayoutAllocationError> for GpuError {
    fn from(error: layout::LayoutAllocationError) -> Self {
        match error {
            layout::LayoutAllocationError::Allocation { what } => Self::Allocation { what },
        }
    }
}

// Context (probe + client)

/// A probed, validated GPU compute context.
///
/// Construction probes for a usable GPU device. It never panics and, on a
/// CPU-only machine, returns
/// [`GpuError::Unavailable`] with a printable reason.
pub struct GpuContext {
    client: ComputeClient<WgpuRuntime>,
    adapter: String,
}

impl core::fmt::Debug for GpuContext {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GpuContext")
            .field("adapter", &self.adapter)
            .finish_non_exhaustive()
    }
}

impl GpuContext {
    /// Probes for a wgpu adapter with `SHADER_INT64` and initialises the
    /// cubecl wgpu client on the default device.
    ///
    /// The probe goes through `wgpu::Instance::request_adapter` directly
    /// because cubecl-wgpu 0.10's own init path panics when no adapter
    /// exists (module docs, "Runtime choice").
    ///
    /// # Errors
    ///
    /// [`GpuError::Unavailable`] when no adapter exists or the adapter
    /// lacks `SHADER_INT64` (required — module docs).
    pub fn new() -> Result<Self, GpuError> {
        let instance = wgpu::Instance::default();
        let adapter =
            cubecl::future::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            }))
            .map_err(|e| GpuError::Unavailable {
                reason: format!("no wgpu adapter: {e}"),
            })?;
        let info = adapter.get_info();
        if !adapter.features().contains(wgpu::Features::SHADER_INT64) {
            return Err(GpuError::Unavailable {
                reason: format!(
                    "adapter '{}' ({:?}) lacks SHADER_INT64 (required by the i64 \
                     fusion law — see the gpu module docs)",
                    info.name, info.backend
                ),
            });
        }
        let client = WgpuRuntime::client(&WgpuDevice::default());
        Ok(Self {
            client,
            adapter: format!(
                "{} ({:?}, driver {})",
                info.name, info.backend, info.driver_info
            ),
        })
    }

    /// Formatted name, backend, and driver information for the selected adapter.
    #[must_use]
    pub fn adapter(&self) -> &str {
        &self.adapter
    }

    fn upload_words(&self, words: &[u32]) -> Result<Handle, GpuError> {
        let mut bytes = reserved_vec(
            checked_len(words.len(), 4, "word upload bytes")?,
            "word upload bytes",
        )?;
        for word in words {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        Ok(self
            .client
            .create(cubecl::bytes::Bytes::from_bytes_vec(bytes)))
    }

    fn upload_f32s(&self, values: &[f32]) -> Result<Handle, GpuError> {
        let mut bytes = reserved_vec(
            checked_len(values.len(), 4, "float upload bytes")?,
            "float upload bytes",
        )?;
        for v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Ok(self
            .client
            .create(cubecl::bytes::Bytes::from_bytes_vec(bytes)))
    }

    fn upload_i32s(&self, values: &[i32]) -> Result<Handle, GpuError> {
        let mut bytes = reserved_vec(
            checked_len(values.len(), 4, "integer upload bytes")?,
            "integer upload bytes",
        )?;
        for v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Ok(self
            .client
            .create(cubecl::bytes::Bytes::from_bytes_vec(bytes)))
    }

    fn read_words(&self, handle: Handle) -> Result<Vec<u32>, GpuError> {
        let bytes = self.client.read_one(handle).map_err(|e| GpuError::Device {
            what: format!("{e:?}"),
        })?;
        let mut words = reserved_vec(bytes.len() / 4, "word readback")?;
        words.extend(
            bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
        );
        Ok(words)
    }

    fn read_f32s(&self, handle: Handle) -> Result<Vec<f32>, GpuError> {
        let bytes = self.client.read_one(handle).map_err(|e| GpuError::Device {
            what: format!("{e:?}"),
        })?;
        let mut values = reserved_vec(bytes.len() / 4, "float readback")?;
        values.extend(
            bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
        );
        Ok(values)
    }
}

/// A safe `ArrayArg` for a buffer of `len` elements — the length is the
/// element count of the uploaded slice, discharged by construction at
/// every call site (module docs, "Safety").
fn array_arg(handle: &Handle, len: usize) -> ArrayArg<WgpuRuntime> {
    let binding: TensorBinding<WgpuRuntime> = TensorBinding {
        handle: handle.clone().binding(),
        strides: [1].into(),
        shape: [len.max(1)].into(),
        runtime: PhantomData,
    };
    binding.into_array_arg()
}

/// The 3×3 rotation (row-major) + translation of a pose, as the 12 `f32`
/// values the kernels consume. Columns are extracted exactly (rotation of
/// the basis vectors in `f64`), then cast — the single documented
/// f64→f32 geometry boundary.
fn pose_matrix<A: Frame, B: Frame>(pose: &Pose<A, B>) -> [f32; 12] {
    let r = pose.rotation();
    let c0 = r.rotate_vector([1.0, 0.0, 0.0]);
    let c1 = r.rotate_vector([0.0, 1.0, 0.0]);
    let c2 = r.rotate_vector([0.0, 0.0, 1.0]);
    let t = pose.translation();
    [
        c0[0] as f32,
        c1[0] as f32,
        c2[0] as f32,
        c0[1] as f32,
        c1[1] as f32,
        c2[1] as f32,
        c0[2] as f32,
        c1[2] as f32,
        c2[2] as f32,
        t[0] as f32,
        t[1] as f32,
        t[2] as f32,
    ]
}

/// The validity mask as a device bitset (LSB-first within each word).
fn validity_words(mask: &ValidityMask, len: usize) -> Result<Vec<u32>, GpuError> {
    let mut words = zeroed_vec(len.div_ceil(32).max(1), 0_u32, "validity bitset")?;
    for i in 0..len {
        if mask.get(i) == Some(true) {
            words[i / 32] |= 1 << (i % 32);
        }
    }
    Ok(words)
}

fn checked_len(len: usize, factor: usize, what: &'static str) -> Result<usize, GpuError> {
    len.checked_mul(factor).ok_or(GpuError::Allocation { what })
}

/// Refuses counts that the device would otherwise silently truncate.
fn launch_count(len: usize, what: &'static str, limit: u32) -> Result<u32, GpuError> {
    u32::try_from(len)
        .ok()
        .filter(|&count| count <= limit)
        .ok_or(GpuError::LaunchTooLarge { what, len })
}

/// Checks host multiplication and the flattened device index space before allocation.
fn launch_len(
    len: usize,
    factor: usize,
    what: &'static str,
    limit: u32,
) -> Result<usize, GpuError> {
    let len = checked_len(len, factor, what)?;
    launch_count(len, what, limit)?;
    Ok(len)
}

/// Validates every per-block index space without allocating the corresponding buffers.
fn block_launch_count(len: usize, limit: u32) -> Result<u32, GpuError> {
    let count = launch_count(len, "block count", limit)?;
    launch_len(
        len,
        layout::WORDS_PER_BLOCK_IMAGE,
        "block image words",
        limit,
    )?;
    launch_len(len, 3, "block origins", limit)?;
    launch_len(
        len,
        geom::THREADS_PER_BLOCK_IMAGE as usize * 2,
        "update counters",
        limit,
    )?;
    Ok(count)
}

fn reserved_vec<T>(len: usize, what: &'static str) -> Result<Vec<T>, GpuError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| GpuError::Allocation { what })?;
    Ok(values)
}

fn zeroed_vec<T: Clone>(len: usize, value: T, what: &'static str) -> Result<Vec<T>, GpuError> {
    let mut values = reserved_vec(len, what)?;
    values.resize(len, value);
    Ok(values)
}

fn flatten_vec3(values: &[[f32; 3]]) -> Result<Vec<f32>, GpuError> {
    let mut flat = reserved_vec(
        checked_len(values.len(), 3, "flattened point coordinates")?,
        "flattened point coordinates",
    )?;
    flat.extend(values.iter().flatten().copied());
    Ok(flat)
}

// Device functions (#[cube]) — shared numeric helpers

/// Round-half-away-from-zero integer division for `d > 0` — the verbatim
/// law of `cpu::div_round_half_away`, with **branchless** sign handling:
/// the 0.10 WGSL path miscompiles i64-valued selects (module docs), while
/// shift/xor/sub are device-verified.
#[cube]
fn div_round_half_away_i64(n: i64, d: i64) -> i64 {
    let m = n >> 63i64; // all-ones when n < 0, zero otherwise
    let adj = (d ^ m) - m; // d when n >= 0, -d when n < 0
    (2i64 * n + adj) / (2i64 * d)
}

/// `true` iff finite (NaN and ±inf fail `v - v == 0`; written with an
/// intermediate so the identical-operand subtraction survives lints —
/// the SUBTRACTION is the point: it maps NaN/±inf to NaN).
#[cube]
#[allow(clippy::eq_op)]
fn is_finite_f32(v: f32) -> bool {
    let probe = v - v;
    probe == 0.0f32
}

/// Encodes a signed distance to fixed point — the `f32` mirror of
/// `sdf_to_fixed`: `round(clamp(d/trunc, ±1)·32767)`, ties away from
/// zero. The caller guarantees `d` finite and `trunc > 0`.
#[cube]
fn encode_sdf_fixed(d: f32, trunc: f32) -> i32 {
    let n = min(max(d / trunc, -1.0f32), 1.0f32);
    let scaled = n * 32767.0f32;
    // Ties away from zero: floor(|x| + 0.5), then the sign. |x| ≤ 32767
    // so +0.5 is exact in f32 and the floor is exact.
    let mag = (scaled.abs() + 0.5f32).floor();
    let mi = i32::cast_from(mag);
    if scaled < 0.0f32 { -mi } else { mi }
}

/// The verbatim `cpu::fuse_voxel` integer law, one voxel, packed into a
/// single non-negative `i64`:
/// `(sdf+32767) + weight·2¹⁶ + m2·2³² + sources·2⁴⁸` (multiplication by
/// power-of-two constants instead of unverified 64-bit left shifts —
/// module docs). `w ≥ 1` is guaranteed by parameter validation.
#[cube]
fn fuse_packed(
    prev_sdf: i32,
    prev_weight: u32,
    prev_m2: u32,
    prev_sources: u32,
    d_fixed: i32,
    w: u32,
    w_max: u32,
    bit: u32,
) -> i64 {
    let w_old = i64::cast_from(prev_weight);
    let w_obs = i64::cast_from(w);
    // Step 2 — mean.
    let den = w_old + w_obs;
    let num = w_old * i64::cast_from(prev_sdf) + w_obs * i64::cast_from(d_fixed);
    let sdf_new = i64::clamp(div_round_half_away_i64(num, den), -32767i64, 32767i64);
    // Step 3 — weight.
    let w_sum = prev_weight + w;
    let weight_new = if w_sum < w_max { w_sum } else { w_max };
    // Step 4 — Welford m2 (Q8.8, saturating).
    let r0 = i64::cast_from(d_fixed) - i64::cast_from(prev_sdf);
    let r1 = i64::cast_from(d_fixed) - sdf_new;
    let inc = div_round_half_away_i64(w_obs * r0 * r1 * 256i64, 1073676289i64);
    let m2_new = i64::clamp(i64::cast_from(prev_m2) + inc, 0i64, 65535i64);
    // Step 5 — sources.
    let sources_new = prev_sources | bit;
    (sdf_new + 32767i64)
        + i64::cast_from(weight_new) * 65536i64
        + m2_new * 4294967296i64
        + i64::cast_from(sources_new) * 281474976710656i64
}

/// One voxel's state loaded from its quad words (`k` = voxel within the
/// quad): packed as `fuse_packed`'s output so load and store share one
/// convention.
#[cube]
fn half_u16(w0: u32, w1: u32, k: u32) -> u32 {
    let word = if k < 2u32 { w0 } else { w1 };
    (word >> ((k % 2u32) * 16u32)) & 65535u32
}

/// Writes a 16-bit half back into its quad word pair, returning the new
/// `(w0, w1)` packed as an i64 (`w0 + w1·2³²`) to keep the helper single-
/// valued.
#[cube]
fn store_half_u16(w0: u32, w1: u32, k: u32, half: u32) -> i64 {
    let shift = (k % 2u32) * 16u32;
    let keep = 65535u32 << (16u32 - shift); // mask of the OTHER half
    let mut nw0 = w0;
    let mut nw1 = w1;
    if k < 2u32 {
        nw0 = (w0 & keep) | (half << shift);
    } else {
        nw1 = (w1 & keep) | (half << shift);
    }
    i64::cast_from(nw0) + i64::cast_from(nw1) * 4294967296i64
}

/// The signed value of a stored sdf halfword (two's complement 16-bit).
#[cube]
fn sdf_from_half(half: u32) -> i32 {
    i32::cast_from(half) - i32::cast_from((half >> 15u32) & 1u32) * 65536i32
}

/// One bit of the validity bitset.
#[cube]
fn validity_bit(validity: &Array<u32>, i: u32) -> u32 {
    (validity[(i / 32u32) as usize] >> (i % 32u32)) & 1u32
}

/// The voxel-centre coordinate along one axis: `(g + 0.5)·voxel_size` in
/// `f32` for global voxel index `g` (the f32 mirror of
/// `auga_core::map::voxel_center` — divergence bounded in the module
/// docs' tolerance derivation).
#[cube]
fn centre_axis(block: i32, voxel: u32, voxel_size: f32) -> f32 {
    let g = block * 8i32 + i32::cast_from(voxel);
    (f32::cast_from(g) + 0.5f32) * voxel_size
}

/// Union containment in source order. Time was selected exactly on the host.
/// The header stores active count and the one per-mask Q0.16 factor.
#[cube]
fn mask_factor(mask: &Array<u32>, p0: f32, p1: f32, p2: f32) -> u32 {
    let mut factor = 65536u32;
    for i in 0..mask[0] {
        let base = 2usize + i as usize * 6usize;
        if p0 >= f32::reinterpret(mask[base])
            && p1 >= f32::reinterpret(mask[base + 1])
            && p2 >= f32::reinterpret(mask[base + 2])
            && p0 <= f32::reinterpret(mask[base + 3])
            && p1 <= f32::reinterpret(mask[base + 4])
            && p2 <= f32::reinterpret(mask[base + 5])
        {
            factor = mask[1];
        }
    }
    factor
}

/// Pixel-centre measured hit (not the slab corner or projected voxel).
#[cube]
#[allow(clippy::too_many_arguments)]
fn depth_element_factor(
    mask: &Array<u32>,
    s2w: &Array<f32>,
    u: u32,
    v: u32,
    depth: f32,
    fx: f32,
    fy: f32,
    cx: f32,
    cy: f32,
) -> u32 {
    let x = (f32::cast_from(u) + 0.5f32 - cx) / fx * depth;
    let y = (f32::cast_from(v) + 0.5f32 - cy) / fy * depth;
    let p0 = s2w[0] * x + s2w[1] * y + s2w[2] * depth + s2w[9];
    let p1 = s2w[3] * x + s2w[4] * y + s2w[5] * depth + s2w[10];
    let p2 = s2w[6] * x + s2w[7] * y + s2w[8] * depth + s2w[11];
    mask_factor(mask, p0, p1, p2)
}

/// CPU apply_factor_q16: round half up. w <= 65535, factor <= 65536,
/// so w*factor + 32768 <= 4294934528 fits u32, even at identity.
#[cube]
fn masked_voxel_weight(mask: &Array<u32>, c0: f32, c1: f32, c2: f32, w: u32) -> u32 {
    (w * mask_factor(mask, c0, c1, c2) + 32768u32) / 65536u32
}

// Mark kernels: one thread per element, fixed output slot of 8 f32s:
// [flag, lo0, lo1, lo2, hi0, hi1, hi2, 0] — flag 0 = invalid (counted
// skipped_invalid), 1 = valid AABB, 2 = degenerate (counted
// skipped_degenerate), 3 = dynamics-excluded (counted excluded_elements).
// No atomics, no order dependence.

#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn mark_points_kernel(
    out: &mut Array<f32>,
    xyz: &Array<f32>,
    normals: &Array<f32>,
    validity: &Array<u32>,
    mask: &Array<u32>,
    grid_x: u32,
    count: u32,
    trunc: f32,
) {
    let i = (CUBE_POS_Y * grid_x + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X;
    if i < count {
        let e = i as usize * 8;
        let p0 = xyz[(i * 3u32) as usize];
        let p1 = xyz[(i * 3u32 + 1u32) as usize];
        let p2 = xyz[(i * 3u32 + 2u32) as usize];
        let n0 = normals[(i * 3u32) as usize];
        let n1 = normals[(i * 3u32 + 1u32) as usize];
        let n2 = normals[(i * 3u32 + 2u32) as usize];
        let finite = is_finite_f32(p0)
            && is_finite_f32(p1)
            && is_finite_f32(p2)
            && is_finite_f32(n0)
            && is_finite_f32(n1)
            && is_finite_f32(n2);
        if validity_bit(validity, i) == 1u32 && finite {
            if mask_factor(mask, p0, p1, p2) == 0u32 {
                out[e] = 3.0f32; // excluded_elements, counted only here
            } else {
                out[e] = 1.0f32;
                out[e + 1] = p0 - trunc;
                out[e + 2] = p1 - trunc;
                out[e + 3] = p2 - trunc;
                out[e + 4] = p0 + trunc;
                out[e + 5] = p1 + trunc;
                out[e + 6] = p2 + trunc;
            }
        } else {
            // Mask-invalid and non-finite both count skipped_invalid for
            // points — exactly the CPU rule.
            out[e] = 0.0f32;
        }
    }
}

#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn mark_rays_kernel(
    out: &mut Array<f32>,
    rays: &Array<f32>,
    validity: &Array<u32>,
    mask: &Array<u32>,
    grid_x: u32,
    count: u32,
    trunc: f32,
    half_voxel: f32,
) {
    let i = (CUBE_POS_Y * grid_x + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X;
    if i < count {
        let e = i as usize * 8;
        if validity_bit(validity, i) == 0u32 {
            out[e] = 0.0f32; // mask-invalid: skipped_invalid
        } else {
            let o0 = rays[(i * 6u32) as usize];
            let o1 = rays[(i * 6u32 + 1u32) as usize];
            let o2 = rays[(i * 6u32 + 2u32) as usize];
            let e0 = rays[(i * 6u32 + 3u32) as usize];
            let e1 = rays[(i * 6u32 + 4u32) as usize];
            let e2 = rays[(i * 6u32 + 5u32) as usize];
            let d0 = e0 - o0;
            let d1 = e1 - o1;
            let d2 = e2 - o2;
            let len_sq = d0 * d0 + d1 * d1 + d2 * d2;
            let len = len_sq.sqrt();
            let finite = is_finite_f32(o0)
                && is_finite_f32(o1)
                && is_finite_f32(o2)
                && is_finite_f32(e0)
                && is_finite_f32(e1)
                && is_finite_f32(e2)
                && is_finite_f32(len);
            if finite && len > 0.0f32 {
                if mask_factor(mask, e0, e1, e2) == 0u32 {
                    out[e] = 3.0f32;
                } else {
                    let s_near = max(len - trunc, 0.0f32);
                    let inv = 1.0f32 / len;
                    let u0 = d0 * inv;
                    let u1 = d1 * inv;
                    let u2 = d2 * inv;
                    let a0 = o0 + s_near * u0;
                    let a1 = o1 + s_near * u1;
                    let a2 = o2 + s_near * u2;
                    let b0 = o0 + len * u0;
                    let b1 = o1 + len * u1;
                    let b2 = o2 + len * u2;
                    out[e] = 1.0f32;
                    out[e + 1] = min(a0, b0) - half_voxel;
                    out[e + 2] = min(a1, b1) - half_voxel;
                    out[e + 3] = min(a2, b2) - half_voxel;
                    out[e + 4] = max(a0, b0) + half_voxel;
                    out[e + 5] = max(a1, b1) + half_voxel;
                    out[e + 6] = max(a2, b2) + half_voxel;
                }
            } else {
                out[e] = 2.0f32; // degenerate ray: skipped_degenerate
            }
        }
    }
}

#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn mark_depth_kernel(
    out: &mut Array<f32>,
    depth: &Array<f32>,
    validity: &Array<u32>,
    s2w: &Array<f32>, // sensor→world: rows 0..9, translation 9..12
    mask: &Array<u32>,
    grid_x: u32,
    count: u32,
    width: u32,
    fx: f32,
    fy: f32,
    cx: f32,
    cy: f32,
    trunc: f32,
) {
    let i = (CUBE_POS_Y * grid_x + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X;
    if i < count {
        let e = i as usize * 8;
        let d = depth[i as usize];
        if validity_bit(validity, i) == 1u32 && is_finite_f32(d) && d > 0.0f32 {
            if depth_element_factor(mask, s2w, i % width, i / width, d, fx, fy, cx, cy) == 0u32 {
                out[e] = 3.0f32;
            } else {
                let u = f32::cast_from(i % width);
                let v = f32::cast_from(i / width);
                let z0 = max(d - trunc, 0.0f32);
                let z1 = d + trunc;
                // Corner 0 (du = dv = 0, z = z0) seeds the AABB; corners 1..8
                // fold in via min/max.
                let x = (u - cx) / fx * z0;
                let y = (v - cy) / fy * z0;
                let mut lo0 = s2w[0] * x + s2w[1] * y + s2w[2] * z0 + s2w[9];
                let mut lo1 = s2w[3] * x + s2w[4] * y + s2w[5] * z0 + s2w[10];
                let mut lo2 = s2w[6] * x + s2w[7] * y + s2w[8] * z0 + s2w[11];
                let mut hi0 = lo0;
                let mut hi1 = lo1;
                let mut hi2 = lo2;
                for corner in 1..8u32 {
                    let z = if corner < 4u32 { z0 } else { z1 };
                    let du = f32::cast_from(corner & 1u32);
                    let dv = f32::cast_from((corner >> 1u32) & 1u32);
                    let x = (u + du - cx) / fx * z;
                    let y = (v + dv - cy) / fy * z;
                    let p0 = s2w[0] * x + s2w[1] * y + s2w[2] * z + s2w[9];
                    let p1 = s2w[3] * x + s2w[4] * y + s2w[5] * z + s2w[10];
                    let p2 = s2w[6] * x + s2w[7] * y + s2w[8] * z + s2w[11];
                    lo0 = min(lo0, p0);
                    lo1 = min(lo1, p1);
                    lo2 = min(lo2, p2);
                    hi0 = max(hi0, p0);
                    hi1 = max(hi1, p1);
                    hi2 = max(hi2, p2);
                }
                out[e] = 1.0f32;
                out[e + 1] = lo0;
                out[e + 2] = lo1;
                out[e + 3] = lo2;
                out[e + 4] = hi0;
                out[e + 5] = hi1;
                out[e + 6] = hi2;
            }
        } else {
            out[e] = 0.0f32; // invalid pixel: skipped_invalid
        }
    }
}

// Update kernels: one cube (128 units) per block image; unit q owns voxel
// quad q — exclusive words, no atomics. Elements apply sequentially in
// buffer index order inside each voxel (the CPU spec's order). Stats hold
// two planes of n_blocks*128 words: fused updates, then suppressed voxels.

/// Loads quad state, folds `updates(k) → d_fixed?` over the 4 voxels via
/// the shared fuse law, stores quad state + per-thread count. Since cube
/// functions cannot capture closures, the three kernels below inline this
/// pattern; their bodies differ only in the per-voxel geometry.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn update_points_kernel(
    blocks: &mut Array<u32>,
    stats: &mut Array<u32>,
    ids: &Array<i32>,
    xyz: &Array<f32>,
    normals: &Array<f32>,
    validity: &Array<u32>,
    mask: &Array<u32>,
    grid_x: u32,
    n_blocks: u32,
    n_points: u32,
    trunc: f32,
    voxel_size: f32,
    w: u32,
    w_max: u32,
    bit: u32,
) {
    let b = CUBE_POS_Y * grid_x + CUBE_POS_X;
    if b < n_blocks {
        let q = UNIT_POS_X;
        let base = b as usize * 1280usize;
        let wi = (q * 2u32) as usize;
        let mut sdf_w0 = blocks[base + wi];
        let mut sdf_w1 = blocks[base + wi + 1];
        let mut wgt_w0 = blocks[base + 256usize + wi];
        let mut wgt_w1 = blocks[base + 256usize + wi + 1];
        let mut m2_w0 = blocks[base + 512usize + wi];
        let mut m2_w1 = blocks[base + 512usize + wi + 1];
        let mut src_w = blocks[base + 1152usize + q as usize];
        let bx = ids[(b * 3u32) as usize];
        let by = ids[(b * 3u32 + 1u32) as usize];
        let bz = ids[(b * 3u32 + 2u32) as usize];
        let mut fused = 0u32;
        let mut suppressed = 0u32;
        for k in 0..4u32 {
            let j = q * 4u32 + k;
            let c0 = centre_axis(bx, j & 7u32, voxel_size);
            let c1 = centre_axis(by, (j >> 3u32) & 7u32, voxel_size);
            let c2 = centre_axis(bz, j >> 6u32, voxel_size);
            let mut sdf = sdf_from_half(half_u16(sdf_w0, sdf_w1, k));
            let mut wgt = half_u16(wgt_w0, wgt_w1, k);
            let mut m2 = half_u16(m2_w0, m2_w1, k);
            let mut src = (src_w >> (k * 8u32)) & 255u32;
            let w_eff = masked_voxel_weight(mask, c0, c1, c2, w);
            if w_eff == 0u32 {
                suppressed += 1u32;
            } else {
                for i in 0..n_points {
                    if validity_bit(validity, i) == 1u32 {
                        let p0 = xyz[(i * 3u32) as usize];
                        let p1 = xyz[(i * 3u32 + 1u32) as usize];
                        let p2 = xyz[(i * 3u32 + 2u32) as usize];
                        let n0 = normals[(i * 3u32) as usize];
                        let n1 = normals[(i * 3u32 + 1u32) as usize];
                        let n2 = normals[(i * 3u32 + 2u32) as usize];
                        let finite = is_finite_f32(p0)
                            && is_finite_f32(p1)
                            && is_finite_f32(p2)
                            && is_finite_f32(n0)
                            && is_finite_f32(n1)
                            && is_finite_f32(n2);
                        if finite && mask_factor(mask, p0, p1, p2) != 0u32 {
                            let r0 = c0 - p0;
                            let r1 = c1 - p1;
                            let r2 = c2 - p2;
                            let dist_sq = r0 * r0 + r1 * r1 + r2 * r2;
                            if dist_sq <= trunc * trunc {
                                let d = n0 * r0 + n1 * r1 + n2 * r2;
                                if is_finite_f32(d) {
                                    let d_fixed = encode_sdf_fixed(d, trunc);
                                    let pk =
                                        fuse_packed(sdf, wgt, m2, src, d_fixed, w_eff, w_max, bit);
                                    sdf = i32::cast_from(pk & 65535i64) - 32767i32;
                                    wgt = u32::cast_from((pk / 65536i64) & 65535i64);
                                    m2 = u32::cast_from((pk / 4294967296i64) & 65535i64);
                                    src = u32::cast_from(pk / 281474976710656i64);
                                    fused += 1u32;
                                }
                            }
                        }
                    }
                }
            }
            let sdf_half = (u32::cast_from(sdf + 32767i32) + 32769u32) & 65535u32;
            let sw = store_half_u16(sdf_w0, sdf_w1, k, sdf_half);
            sdf_w0 = u32::cast_from(sw & 4294967295i64);
            sdf_w1 = u32::cast_from(sw / 4294967296i64);
            let ww = store_half_u16(wgt_w0, wgt_w1, k, wgt);
            wgt_w0 = u32::cast_from(ww & 4294967295i64);
            wgt_w1 = u32::cast_from(ww / 4294967296i64);
            let mw = store_half_u16(m2_w0, m2_w1, k, m2);
            m2_w0 = u32::cast_from(mw & 4294967295i64);
            m2_w1 = u32::cast_from(mw / 4294967296i64);
            src_w = (src_w & (4294967295u32 - (255u32 << (k * 8u32)))) | (src << (k * 8u32));
        }
        blocks[base + wi] = sdf_w0;
        blocks[base + wi + 1] = sdf_w1;
        blocks[base + 256usize + wi] = wgt_w0;
        blocks[base + 256usize + wi + 1] = wgt_w1;
        blocks[base + 512usize + wi] = m2_w0;
        blocks[base + 512usize + wi + 1] = m2_w1;
        blocks[base + 1152usize + q as usize] = src_w;
        stats[(b * 128u32 + q) as usize] = fused;
        stats[((n_blocks + b) * 128u32 + q) as usize] = suppressed;
    }
}

#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn update_rays_kernel(
    blocks: &mut Array<u32>,
    stats: &mut Array<u32>,
    ids: &Array<i32>,
    rays: &Array<f32>,
    validity: &Array<u32>,
    mask: &Array<u32>,
    grid_x: u32,
    n_blocks: u32,
    n_rays: u32,
    trunc: f32,
    voxel_size: f32,
    half_voxel: f32,
    w: u32,
    w_max: u32,
    bit: u32,
) {
    let b = CUBE_POS_Y * grid_x + CUBE_POS_X;
    if b < n_blocks {
        let q = UNIT_POS_X;
        let base = b as usize * 1280usize;
        let wi = (q * 2u32) as usize;
        let mut sdf_w0 = blocks[base + wi];
        let mut sdf_w1 = blocks[base + wi + 1];
        let mut wgt_w0 = blocks[base + 256usize + wi];
        let mut wgt_w1 = blocks[base + 256usize + wi + 1];
        let mut m2_w0 = blocks[base + 512usize + wi];
        let mut m2_w1 = blocks[base + 512usize + wi + 1];
        let mut src_w = blocks[base + 1152usize + q as usize];
        let bx = ids[(b * 3u32) as usize];
        let by = ids[(b * 3u32 + 1u32) as usize];
        let bz = ids[(b * 3u32 + 2u32) as usize];
        let mut fused = 0u32;
        let mut suppressed = 0u32;
        for k in 0..4u32 {
            let j = q * 4u32 + k;
            let c0 = centre_axis(bx, j & 7u32, voxel_size);
            let c1 = centre_axis(by, (j >> 3u32) & 7u32, voxel_size);
            let c2 = centre_axis(bz, j >> 6u32, voxel_size);
            let mut sdf = sdf_from_half(half_u16(sdf_w0, sdf_w1, k));
            let mut wgt = half_u16(wgt_w0, wgt_w1, k);
            let mut m2 = half_u16(m2_w0, m2_w1, k);
            let mut src = (src_w >> (k * 8u32)) & 255u32;
            let w_eff = masked_voxel_weight(mask, c0, c1, c2, w);
            if w_eff == 0u32 {
                suppressed += 1u32;
            } else {
                for i in 0..n_rays {
                    if validity_bit(validity, i) == 1u32 {
                        let o0 = rays[(i * 6u32) as usize];
                        let o1 = rays[(i * 6u32 + 1u32) as usize];
                        let o2 = rays[(i * 6u32 + 2u32) as usize];
                        let e0 = rays[(i * 6u32 + 3u32) as usize];
                        let e1 = rays[(i * 6u32 + 4u32) as usize];
                        let e2 = rays[(i * 6u32 + 5u32) as usize];
                        let d0 = e0 - o0;
                        let d1 = e1 - o1;
                        let d2 = e2 - o2;
                        let len = (d0 * d0 + d1 * d1 + d2 * d2).sqrt();
                        let finite = is_finite_f32(o0)
                            && is_finite_f32(o1)
                            && is_finite_f32(o2)
                            && is_finite_f32(e0)
                            && is_finite_f32(e1)
                            && is_finite_f32(e2)
                            && is_finite_f32(len);
                        if finite && len > 0.0f32 && mask_factor(mask, e0, e1, e2) != 0u32 {
                            let inv = 1.0f32 / len;
                            let u0 = d0 * inv;
                            let u1 = d1 * inv;
                            let u2 = d2 * inv;
                            let r0 = c0 - o0;
                            let r1 = c1 - o1;
                            let r2 = c2 - o2;
                            let s = r0 * u0 + r1 * u1 + r2 * u2;
                            let s_near = max(len - trunc, 0.0f32);
                            if s >= s_near && s <= len {
                                let p0 = r0 - s * u0;
                                let p1 = r1 - s * u1;
                                let p2 = r2 - s * u2;
                                let r_sq = p0 * p0 + p1 * p1 + p2 * p2;
                                if r_sq <= half_voxel * half_voxel {
                                    let d = len - s;
                                    if is_finite_f32(d) {
                                        let d_fixed = encode_sdf_fixed(d, trunc);
                                        let pk = fuse_packed(
                                            sdf, wgt, m2, src, d_fixed, w_eff, w_max, bit,
                                        );
                                        sdf = i32::cast_from(pk & 65535i64) - 32767i32;
                                        wgt = u32::cast_from((pk / 65536i64) & 65535i64);
                                        m2 = u32::cast_from((pk / 4294967296i64) & 65535i64);
                                        src = u32::cast_from(pk / 281474976710656i64);
                                        fused += 1u32;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let sdf_half = (u32::cast_from(sdf + 32767i32) + 32769u32) & 65535u32;
            let sw = store_half_u16(sdf_w0, sdf_w1, k, sdf_half);
            sdf_w0 = u32::cast_from(sw & 4294967295i64);
            sdf_w1 = u32::cast_from(sw / 4294967296i64);
            let ww = store_half_u16(wgt_w0, wgt_w1, k, wgt);
            wgt_w0 = u32::cast_from(ww & 4294967295i64);
            wgt_w1 = u32::cast_from(ww / 4294967296i64);
            let mw = store_half_u16(m2_w0, m2_w1, k, m2);
            m2_w0 = u32::cast_from(mw & 4294967295i64);
            m2_w1 = u32::cast_from(mw / 4294967296i64);
            src_w = (src_w & (4294967295u32 - (255u32 << (k * 8u32)))) | (src << (k * 8u32));
        }
        blocks[base + wi] = sdf_w0;
        blocks[base + wi + 1] = sdf_w1;
        blocks[base + 256usize + wi] = wgt_w0;
        blocks[base + 256usize + wi + 1] = wgt_w1;
        blocks[base + 512usize + wi] = m2_w0;
        blocks[base + 512usize + wi + 1] = m2_w1;
        blocks[base + 1152usize + q as usize] = src_w;
        stats[(b * 128u32 + q) as usize] = fused;
        stats[((n_blocks + b) * 128u32 + q) as usize] = suppressed;
    }
}

#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn update_depth_kernel(
    blocks: &mut Array<u32>,
    stats: &mut Array<u32>,
    ids: &Array<i32>,
    depth: &Array<f32>,
    validity: &Array<u32>,
    w2s: &Array<f32>, // world→sensor: rows 0..9, translation 9..12
    s2w: &Array<f32>,
    mask: &Array<u32>,
    grid_x: u32,
    n_blocks: u32,
    width: u32,
    height: u32,
    fx: f32,
    fy: f32,
    cx: f32,
    cy: f32,
    trunc: f32,
    voxel_size: f32,
    w: u32,
    w_max: u32,
    bit: u32,
) {
    let b = CUBE_POS_Y * grid_x + CUBE_POS_X;
    if b < n_blocks {
        let q = UNIT_POS_X;
        let base = b as usize * 1280usize;
        let wi = (q * 2u32) as usize;
        let mut sdf_w0 = blocks[base + wi];
        let mut sdf_w1 = blocks[base + wi + 1];
        let mut wgt_w0 = blocks[base + 256usize + wi];
        let mut wgt_w1 = blocks[base + 256usize + wi + 1];
        let mut m2_w0 = blocks[base + 512usize + wi];
        let mut m2_w1 = blocks[base + 512usize + wi + 1];
        let mut src_w = blocks[base + 1152usize + q as usize];
        let bx = ids[(b * 3u32) as usize];
        let by = ids[(b * 3u32 + 1u32) as usize];
        let bz = ids[(b * 3u32 + 2u32) as usize];
        let mut fused = 0u32;
        let mut suppressed = 0u32;
        for k in 0..4u32 {
            let j = q * 4u32 + k;
            let c0 = centre_axis(bx, j & 7u32, voxel_size);
            let c1 = centre_axis(by, (j >> 3u32) & 7u32, voxel_size);
            let c2 = centre_axis(bz, j >> 6u32, voxel_size);
            let mut sdf = sdf_from_half(half_u16(sdf_w0, sdf_w1, k));
            let mut wgt = half_u16(wgt_w0, wgt_w1, k);
            let mut m2 = half_u16(m2_w0, m2_w1, k);
            let mut src = (src_w >> (k * 8u32)) & 255u32;
            let w_eff = masked_voxel_weight(mask, c0, c1, c2, w);
            if w_eff == 0u32 {
                suppressed += 1u32;
            } else {
                // Transform the centre into the sensor frame (f32 mirror of
                // the CPU's f64 inverse-view transform).
                let s0 = w2s[0] * c0 + w2s[1] * c1 + w2s[2] * c2 + w2s[9];
                let s1 = w2s[3] * c0 + w2s[4] * c1 + w2s[5] * c2 + w2s[10];
                let s2 = w2s[6] * c0 + w2s[7] * c1 + w2s[8] * c2 + w2s[11];
                if s2 > 0.0f32 {
                    let u_f = (s0 / s2) * fx + cx;
                    let v_f = (s1 / s2) * fy + cy;
                    let in_image = u_f >= 0.0f32
                        && u_f < f32::cast_from(width)
                        && v_f >= 0.0f32
                        && v_f < f32::cast_from(height);
                    if in_image {
                        let ui = u32::cast_from(u_f.floor());
                        let vi = u32::cast_from(v_f.floor());
                        let idx = vi * width + ui;
                        let d_pix = depth[idx as usize];
                        if validity_bit(validity, idx) == 1u32
                            && is_finite_f32(d_pix)
                            && d_pix > 0.0f32
                        {
                            let d = d_pix - s2;
                            if is_finite_f32(d)
                                && d.abs() <= trunc
                                && depth_element_factor(mask, s2w, ui, vi, d_pix, fx, fy, cx, cy)
                                    != 0u32
                            {
                                let d_fixed = encode_sdf_fixed(d, trunc);
                                let pk = fuse_packed(sdf, wgt, m2, src, d_fixed, w_eff, w_max, bit);
                                sdf = i32::cast_from(pk & 65535i64) - 32767i32;
                                wgt = u32::cast_from((pk / 65536i64) & 65535i64);
                                m2 = u32::cast_from((pk / 4294967296i64) & 65535i64);
                                src = u32::cast_from(pk / 281474976710656i64);
                                fused += 1u32;
                            }
                        }
                    }
                }
            }
            let sdf_half = (u32::cast_from(sdf + 32767i32) + 32769u32) & 65535u32;
            let sw = store_half_u16(sdf_w0, sdf_w1, k, sdf_half);
            sdf_w0 = u32::cast_from(sw & 4294967295i64);
            sdf_w1 = u32::cast_from(sw / 4294967296i64);
            let ww = store_half_u16(wgt_w0, wgt_w1, k, wgt);
            wgt_w0 = u32::cast_from(ww & 4294967295i64);
            wgt_w1 = u32::cast_from(ww / 4294967296i64);
            let mw = store_half_u16(m2_w0, m2_w1, k, m2);
            m2_w0 = u32::cast_from(mw & 4294967295i64);
            m2_w1 = u32::cast_from(mw / 4294967296i64);
            src_w = (src_w & (4294967295u32 - (255u32 << (k * 8u32)))) | (src << (k * 8u32));
        }
        blocks[base + wi] = sdf_w0;
        blocks[base + wi + 1] = sdf_w1;
        blocks[base + 256usize + wi] = wgt_w0;
        blocks[base + 256usize + wi + 1] = wgt_w1;
        blocks[base + 512usize + wi] = m2_w0;
        blocks[base + 512usize + wi + 1] = m2_w1;
        blocks[base + 1152usize + q as usize] = src_w;
        stats[(b * 128u32 + q) as usize] = fused;
        stats[((n_blocks + b) * 128u32 + q) as usize] = suppressed;
    }
}

/// The i64 op-set conformance kernel (gated test `device_i64_conformance`
/// pins it against a CPU mirror): exercises exactly the operations the
/// fuse law relies on — mul/add/sub, branchless round-half-away division
/// (shift/xor), clamp, mask, power-of-two pack/unpack — on mixed-sign
/// lanes.
#[cube(launch)]
fn i64_conformance_kernel(io: &mut Array<u32>, n: u32) {
    let i = ABSOLUTE_POS;
    if i < n as usize {
        let a = i64::cast_from(io[i]) - 512i64;
        let sdf = a * 37i64;
        let d_fixed = 0i64 - a * 11i64;
        let num = 63i64 * sdf + d_fixed;
        let sdf_new = i64::clamp(div_round_half_away_i64(num, 64i64), -32767i64, 32767i64);
        let r0 = d_fixed - sdf;
        let r1 = d_fixed - sdf_new;
        let inc = div_round_half_away_i64(r0 * r1 * 256i64, 1073676289i64);
        let packed = (sdf_new + 32767i64) + i64::clamp(inc, 0i64, 65535i64) * 65536i64;
        io[i] = u32::cast_from(packed & 65535i64) + (u32::cast_from(packed / 65536i64) << 16u32);
    }
}

/// The CPU mirror of the private `i64_conformance_kernel` (same ops through
/// `std` i64 arithmetic) — the gated test asserts bit equality per lane.
#[must_use]
pub fn i64_conformance_reference(lane: u32) -> u32 {
    let a = i64::from(lane) - 512;
    let sdf = a * 37;
    let d_fixed = -a * 11;
    let num = 63 * sdf + d_fixed;
    let adj = if num >= 0 { 64 } else { -64 };
    let sdf_new = ((2 * num + adj) / 128).clamp(-32767, 32767);
    let r0 = d_fixed - sdf;
    let r1 = d_fixed - sdf_new;
    let m2num = r0 * r1 * 256;
    let m2adj = if m2num >= 0 {
        1_073_676_289
    } else {
        -1_073_676_289
    };
    let inc = (2 * m2num + m2adj) / (2 * 1_073_676_289);
    let packed = (sdf_new + 32767) + inc.clamp(0, 65535) * 65536;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // packed in [0, 2^32)
    {
        ((packed & 65535) as u32) + ((((packed / 65536) & 65535) as u32) << 16)
    }
}

// Host orchestration

type AssembledBlocks = (u32, Vec<BlockId>, Vec<u32>, Vec<i32>);

/// Per-integrator faults; absent from non-test builds. Separate limits let
/// block refusals reach the post-mark rollback paths with small observations.
#[cfg(test)]
struct TestFaults {
    element_launch_limit: u32,
    block_launch_limit: u32,
    fail_stage_update_once: bool,
}

#[cfg(test)]
impl Default for TestFaults {
    fn default() -> Self {
        Self {
            element_launch_limit: u32::MAX,
            block_launch_limit: u32::MAX,
            fail_stage_update_once: false,
        }
    }
}

/// The GPU integrator: the tier-2 backend implementing the exact
/// [`crate::cpu`] observation contract (same errors, same counters, same
/// allocator seam) with the kernels above.
///
/// One instance owns the map side of the seam exactly like
/// [`CpuIntegrator`](crate::cpu::CpuIntegrator): sequential observations,
/// deterministic candidate order, no atomics, no wall-clock.
pub struct GpuIntegrator {
    params: IntegratorParams,
    alloc: BlockAllocator,
    candidates: Vec<BlockId>,
    scratch_ids: Vec<BlockId>,
    ctx: GpuContext,
    #[cfg(test)]
    test_faults: TestFaults,
}

impl core::fmt::Debug for GpuIntegrator {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GpuIntegrator")
            .field("params", &self.params)
            .field("adapter", &self.ctx.adapter)
            .finish_non_exhaustive()
    }
}

impl GpuIntegrator {
    /// An integrator from a probed context and validated parameters.
    ///
    /// # Errors
    ///
    /// [`GpuError::Integrate`] with
    /// [`IntegrateError::InvalidParams`] for a zero `w_max`/`w_provider`
    /// (the same rule as the CPU integrator).
    pub fn new(ctx: GpuContext, params: IntegratorParams) -> Result<Self, GpuError> {
        if params.w_max == 0 {
            return Err(IntegrateError::InvalidParams {
                what: "w_max must be >= 1",
            }
            .into());
        }
        if params.w_provider == 0 {
            return Err(IntegrateError::InvalidParams {
                what: "w_provider must be >= 1",
            }
            .into());
        }
        Ok(Self {
            params,
            alloc: BlockAllocator::new(),
            candidates: Vec::new(),
            scratch_ids: Vec::new(),
            ctx,
            #[cfg(test)]
            test_faults: TestFaults::default(),
        })
    }

    // Constant production limits; test fields and fault branches compile out.
    #[allow(clippy::unused_self, reason = "test builds read per-integrator faults")]
    fn element_launch_limit(&self) -> u32 {
        #[cfg(test)]
        {
            self.test_faults.element_launch_limit
        }
        #[cfg(not(test))]
        {
            u32::MAX
        }
    }

    #[allow(clippy::unused_self, reason = "test builds read per-integrator faults")]
    fn block_launch_limit(&self) -> u32 {
        #[cfg(test)]
        {
            self.test_faults.block_launch_limit
        }
        #[cfg(not(test))]
        {
            u32::MAX
        }
    }

    /// The validated parameters.
    #[must_use]
    pub const fn params(&self) -> &IntegratorParams {
        &self.params
    }

    /// The two-phase allocator and its cumulative rejection counters, as in
    /// the CPU integrator.
    #[must_use]
    pub const fn allocator(&self) -> &BlockAllocator {
        &self.alloc
    }

    /// The probed device description.
    #[must_use]
    pub fn adapter(&self) -> &str {
        self.ctx.adapter()
    }

    /// Integrates one observation — the GPU implementation of the exact
    /// [`CpuIntegrator::integrate`](crate::cpu::CpuIntegrator::integrate)
    /// contract (same validation, same counters, same allocator seam,
    /// same traversal semantics; parity bounds in the
    /// [`gpu` module docs](crate::gpu)).
    ///
    /// # Errors
    ///
    /// [`GpuError::Integrate`] for every case the CPU integrator rejects;
    /// [`GpuError::Device`] when a device readback fails;
    /// [`GpuError::Allocation`] when a host buffer reservation or size calculation fails;
    /// [`GpuError::Mask`] when reserving the empty mask upload fails;
    /// [`GpuError::LaunchTooLarge`] when a count or indexed buffer exceeds u32.
    pub fn integrate(
        &mut self,
        map: &mut Map,
        obs: &GeometryObs,
    ) -> Result<IntegrateStats, GpuError> {
        self.integrate_masked(map, obs, &HullMask::empty())
    }

    /// Integrates with the CPU's two dynamics gates: measured elements in
    /// both passes, and Q0.16 weights at voxel centres.
    ///
    /// # Errors
    ///
    /// [`GpuError::Integrate`] for every case the CPU integrator rejects;
    /// [`GpuError::Device`] when a device readback fails;
    /// [`GpuError::Allocation`] when a host buffer reservation or size calculation fails;
    /// [`GpuError::Mask`] for a source mask exceeding [`layout::MAX_MASK_VOLUMES`]
    /// or a failed upload reservation;
    /// [`GpuError::LaunchTooLarge`] when a count or indexed buffer exceeds u32.
    /// Suppression takes precedence over mask encoding and its errors.
    pub fn integrate_masked(
        &mut self,
        map: &mut Map,
        obs: &GeometryObs,
        mask: &HullMask,
    ) -> Result<IntegrateStats, GpuError> {
        if let Some(stats) = super::preflight::suppression_preflight(obs, mask)? {
            return Ok(stats);
        }
        let upload = layout::MaskUpload::encode(mask, obs.stamp)?;
        let Some(bit) = source_bit(obs.provider) else {
            return Err(IntegrateError::ProviderUnrepresentable {
                provider: obs.provider,
            }
            .into());
        };
        let mut stats = IntegrateStats::default();
        match &obs.evidence {
            GeometryEvidence::DepthMap {
                depth,
                intrinsics,
                view,
                ..
            } => {
                self.integrate_depth(map, obs, depth, intrinsics, view, bit, &upload, &mut stats)?;
            }
            GeometryEvidence::OrientedSurfacePoints {
                xyz,
                normals,
                frame,
                ..
            } => {
                require_world_frame(frame)?;
                self.integrate_points(map, obs, xyz, normals, bit, &upload, &mut stats)?;
            }
            GeometryEvidence::Normals { .. } => {
                return Err(IntegrateError::UnsupportedEvidence {
                    what: "Normals carry orientation without range; no per-voxel signed \
                           distance exists for them",
                }
                .into());
            }
            GeometryEvidence::FreeSpaceRays { rays, frame, .. } => {
                require_world_frame(frame)?;
                self.integrate_rays(map, obs, rays, bit, &upload, &mut stats)?;
            }
        }
        Ok(stats)
    }

    // -- mark-phase host side -----------------------------------------------

    /// Consumes the readback of a mark kernel (8 f32 per element),
    /// counting flags and enumerating marked blocks exactly like the CPU
    /// mark pass, then feeds the ids through the documented
    /// [`BlockAllocator::mark_ids`] GPU seam and compacts. On return
    /// `self.candidates` is the sorted-unique candidate snapshot.
    fn marks_from_aabbs(
        &mut self,
        map: &mut Map,
        obs: &GeometryObs,
        aabbs: &[f32],
        stats: &mut IntegrateStats,
    ) -> Result<Vec<BlockId>, GpuError> {
        self.scratch_ids.clear();
        for slot in aabbs.chunks_exact(8) {
            if slot[0] == 0.0 {
                stats.skipped_invalid += 1;
            } else if slot[0] == 1.0 {
                let lo = [f64::from(slot[1]), f64::from(slot[2]), f64::from(slot[3])];
                let hi = [f64::from(slot[4]), f64::from(slot[5]), f64::from(slot[6])];
                if !enumerate_aabb_blocks(map, lo, hi, &mut self.scratch_ids)? {
                    stats.skipped_degenerate += 1;
                }
            } else if slot[0] == 3.0 {
                stats.excluded_elements += 1;
            } else {
                stats.skipped_degenerate += 1;
            }
        }
        self.alloc
            .mark_ids(&self.scratch_ids)
            .map_err(|_| GpuError::Allocation {
                what: "block marks",
            })?;
        self.candidates.clear();
        self.candidates
            .try_reserve(self.alloc.marks().len())
            .map_err(|_| GpuError::Allocation {
                what: "candidate block ids",
            })?;
        self.candidates.extend_from_slice(self.alloc.marks());
        self.candidates.sort_unstable();
        self.candidates.dedup();
        let mut rollback_ids = reserved_vec(self.candidates.len(), "rollback block ids")?;
        rollback_ids.extend(
            self.candidates
                .iter()
                .copied()
                .filter(|&id| map.block(id).is_none()),
        );
        self.alloc.compact(map, obs.stamp)?;
        Ok(rollback_ids)
    }

    // -- update-phase host side ---------------------------------------------

    fn assemble_blocks(&self, map: &Map) -> Result<AssembledBlocks, GpuError> {
        // Check the allocated subset before packing potentially enormous buffers.
        // Callers roll back mark-phase allocations if this validation refuses.
        let n_blocks = block_launch_count(
            self.candidates
                .iter()
                .filter(|&&id| map.block(id).is_some())
                .count(),
            self.block_launch_limit(),
        )?;
        let mut ids = reserved_vec(self.candidates.len(), "assembled block ids")?;
        let mut words = reserved_vec(
            checked_len(
                self.candidates.len(),
                layout::WORDS_PER_BLOCK_IMAGE,
                "block image words",
            )?,
            "block image words",
        )?;
        let mut origins = reserved_vec(
            checked_len(self.candidates.len(), 3, "block origins")?,
            "block origins",
        )?;
        for &id in &self.candidates {
            let Some(block) = map.block(id) else {
                continue;
            };
            let mut image = [0_u32; layout::WORDS_PER_BLOCK_IMAGE];
            layout::pack_block(block, &mut image);
            words.extend_from_slice(&image);
            origins.extend_from_slice(&[id.x, id.y, id.z]);
            ids.push(id);
        }
        Ok((n_blocks, ids, words, origins))
    }

    /// Uploads the packed blocks, their origins and zeroed per-thread
    /// counters for one update launch. Runs after the mark phase allocated
    /// blocks, so every caller rolls those allocations back on its error.
    fn stage_update(
        &mut self,
        words: &[u32],
        origins: &[i32],
        n_ids: usize,
        what: &'static str,
    ) -> Result<(Handle, Handle, Vec<u32>, Handle), GpuError> {
        #[cfg(test)]
        if core::mem::take(&mut self.test_faults.fail_stage_update_once) {
            return Err(GpuError::Allocation { what });
        }
        let blocks_h = self.ctx.upload_words(words)?;
        let ids_h = self.ctx.upload_i32s(origins)?;
        let stats_words = zeroed_vec(
            checked_len(n_ids, geom::THREADS_PER_BLOCK_IMAGE as usize * 2, what)?,
            0_u32,
            what,
        )?;
        let stats_h = self.ctx.upload_words(&stats_words)?;
        Ok((blocks_h, ids_h, stats_words, stats_h))
    }

    /// Reads back and commits the update-kernel results: unpacks every
    /// uploaded block into the map, sums per-thread counters into the
    /// stats and records per-block observations (exactly the CPU's
    /// per-observation metadata rule).
    #[allow(clippy::too_many_arguments)] // separate GPU handles, ids and CPU metadata are distinct inputs
    fn commit_blocks(
        &self,
        map: &mut Map,
        obs: &GeometryObs,
        ids: &[BlockId],
        rollback_ids: &[BlockId],
        blocks_handle: Handle,
        stats_handle: Handle,
        stats: &mut IntegrateStats,
    ) -> Result<(), GpuError> {
        let words = match self.ctx.read_words(blocks_handle) {
            Ok(words) => words,
            Err(error) => return Err(rollback_failed_update(map, rollback_ids, error)),
        };
        let counters = match self.ctx.read_words(stats_handle) {
            Ok(counters) => counters,
            Err(error) => return Err(rollback_failed_update(map, rollback_ids, error)),
        };
        let threads = geom::THREADS_PER_BLOCK_IMAGE as usize;
        validate_readback_sizes(map, ids, rollback_ids, &words, &counters)?;
        for (i, &id) in ids.iter().enumerate() {
            let mut image = [0_u32; layout::WORDS_PER_BLOCK_IMAGE];
            image.copy_from_slice(
                &words[i * layout::WORDS_PER_BLOCK_IMAGE..(i + 1) * layout::WORDS_PER_BLOCK_IMAGE],
            );
            let fused: u64 = counters[i * threads..(i + 1) * threads]
                .iter()
                .map(|&c| u64::from(c))
                .sum();
            stats.suppressed_voxels += counters
                [(ids.len() + i) * threads..(ids.len() + i + 1) * threads]
                .iter()
                .map(|&c| u64::from(c))
                .sum::<u64>();
            let Some(block) = map.block_mut(id) else {
                continue; // unreachable: assembled from allocated blocks
            };
            *block = layout::unpack_block(&image);
            if fused > 0 {
                map.record_observation(id, obs.stamp);
                stats.updated_blocks += 1;
                stats.fused_updates += fused;
            }
        }
        Ok(())
    }

    // -- per-evidence drivers ------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn integrate_points(
        &mut self,
        map: &mut Map,
        obs: &GeometryObs,
        xyz: &Buf<[f32; 3]>,
        normals: &Buf<[f32; 3]>,
        bit: u8,
        mask: &layout::MaskUpload,
        stats: &mut IntegrateStats,
    ) -> Result<(), GpuError> {
        if xyz.len() != normals.len() {
            return Err(IntegrateError::MalformedEvidence {
                what: "xyz length != normals length",
            }
            .into());
        }
        if obs.validity.len() != xyz.len() {
            return Err(IntegrateError::MalformedEvidence {
                what: "validity length != point count",
            }
            .into());
        }
        // The CPU rule, before any mark or allocation: an active point with a
        // non-unit normal fails the whole observation on both paths.
        validate_normals(normals.as_slice(), &obs.validity)?;
        let n = xyz.len();
        if n == 0 {
            return Ok(());
        }
        let n_elements = launch_count(n, "point count", self.element_launch_limit())?;
        let aabb_len = launch_len(n, 8, "point AABB slots", self.element_launch_limit())?;
        launch_len(
            n,
            3,
            "flattened point coordinates",
            self.element_launch_limit(),
        )?;
        launch_count(
            n.div_ceil(32).max(1),
            "validity bitset",
            self.element_launch_limit(),
        )?;
        // Bounded fallible copy: the runtime takes ownership of upload bytes.
        let mut mask_bytes = Vec::new();
        mask_bytes
            .try_reserve_exact(mask.bytes().len())
            .map_err(|_| GpuError::Allocation {
                what: "mask staging bytes",
            })?;
        mask_bytes.extend_from_slice(mask.bytes());
        let mask_h = self
            .ctx
            .client
            .create(cubecl::bytes::Bytes::from_bytes_vec(mask_bytes));
        let mask_words = mask.bytes().len() / 4;
        let trunc = map.truncation_distance();
        let voxel_size = map.voxel_size();
        let flat_xyz = flatten_vec3(xyz.as_slice())?;
        let flat_normals = flatten_vec3(normals.as_slice())?;
        let validity = validity_words(&obs.validity, n)?;
        let xyz_h = self.ctx.upload_f32s(&flat_xyz)?;
        let normals_h = self.ctx.upload_f32s(&flat_normals)?;
        let validity_h = self.ctx.upload_words(&validity)?;

        // Mark kernel: one thread per point, fixed slots.
        let aabb = zeroed_vec(aabb_len, 0.0_f32, "point AABB slots")?;
        let aabb_h = self.ctx.upload_f32s(&aabb)?;
        let cubes = n_elements.div_ceil(geom::ELEMENT_CUBE_DIM);
        let (gx, gy) = geom::cube_grid(cubes);
        mark_points_kernel::launch::<WgpuRuntime>(
            &self.ctx.client,
            CubeCount::Static(gx, gy, 1),
            CubeDim::new_1d(geom::ELEMENT_CUBE_DIM),
            array_arg(&aabb_h, aabb_len),
            array_arg(&xyz_h, flat_xyz.len()),
            array_arg(&normals_h, flat_normals.len()),
            array_arg(&validity_h, validity.len()),
            array_arg(&mask_h, mask_words),
            gx,
            n_elements,
            trunc,
        );
        let aabbs = self.ctx.read_f32s(aabb_h)?;
        let rollback_ids = self.marks_from_aabbs(map, obs, &aabbs, stats)?;

        // Update kernel: one cube per allocated candidate block.
        let (n_blocks, ids, words, origins) = self
            .assemble_blocks(map)
            .map_err(|error| rollback_failed_update(map, &rollback_ids, error))?;
        if ids.is_empty() {
            return Ok(());
        }
        let (blocks_h, ids_h, stats_words, stats_h) = self
            .stage_update(&words, &origins, ids.len(), "point update counters")
            .map_err(|error| rollback_failed_update(map, &rollback_ids, error))?;
        let (gx, gy) = geom::cube_grid(n_blocks);
        update_points_kernel::launch::<WgpuRuntime>(
            &self.ctx.client,
            CubeCount::Static(gx, gy, 1),
            CubeDim::new_1d(geom::THREADS_PER_BLOCK_IMAGE),
            array_arg(&blocks_h, words.len()),
            array_arg(&stats_h, stats_words.len()),
            array_arg(&ids_h, origins.len()),
            array_arg(&xyz_h, flat_xyz.len()),
            array_arg(&normals_h, flat_normals.len()),
            array_arg(&validity_h, validity.len()),
            array_arg(&mask_h, mask_words),
            gx,
            n_blocks,
            n_elements,
            trunc,
            voxel_size,
            u32::from(self.params.w_provider),
            u32::from(self.params.w_max),
            u32::from(bit),
        );
        self.commit_blocks(map, obs, &ids, &rollback_ids, blocks_h, stats_h, stats)
    }

    fn integrate_rays(
        &mut self,
        map: &mut Map,
        obs: &GeometryObs,
        rays: &Buf<RaySegment>,
        bit: u8,
        mask: &layout::MaskUpload,
        stats: &mut IntegrateStats,
    ) -> Result<(), GpuError> {
        if obs.validity.len() != rays.len() {
            return Err(IntegrateError::MalformedEvidence {
                what: "validity length != ray count",
            }
            .into());
        }
        let n = rays.len();
        if n == 0 {
            return Ok(());
        }
        let n_elements = launch_count(n, "ray count", self.element_launch_limit())?;
        let aabb_len = launch_len(n, 8, "ray AABB slots", self.element_launch_limit())?;
        launch_len(
            n,
            6,
            "flattened ray coordinates",
            self.element_launch_limit(),
        )?;
        launch_count(
            n.div_ceil(32).max(1),
            "validity bitset",
            self.element_launch_limit(),
        )?;
        // Bounded fallible copy: the runtime takes ownership of upload bytes.
        let mut mask_bytes = Vec::new();
        mask_bytes
            .try_reserve_exact(mask.bytes().len())
            .map_err(|_| GpuError::Allocation {
                what: "mask staging bytes",
            })?;
        mask_bytes.extend_from_slice(mask.bytes());
        let mask_h = self
            .ctx
            .client
            .create(cubecl::bytes::Bytes::from_bytes_vec(mask_bytes));
        let mask_words = mask.bytes().len() / 4;
        let trunc = map.truncation_distance();
        let voxel_size = map.voxel_size();
        let half_voxel = voxel_size / 2.0;
        let mut flat_rays = reserved_vec(
            checked_len(n, 6, "flattened ray endpoints")?,
            "flattened ray endpoints",
        )?;
        for seg in rays.as_slice() {
            flat_rays.extend_from_slice(&seg.origin());
            flat_rays.extend_from_slice(&seg.end());
        }
        let validity = validity_words(&obs.validity, n)?;
        let rays_h = self.ctx.upload_f32s(&flat_rays)?;
        let validity_h = self.ctx.upload_words(&validity)?;

        let aabb = zeroed_vec(aabb_len, 0.0_f32, "ray AABB slots")?;
        let aabb_h = self.ctx.upload_f32s(&aabb)?;
        let cubes = n_elements.div_ceil(geom::ELEMENT_CUBE_DIM);
        let (gx, gy) = geom::cube_grid(cubes);
        mark_rays_kernel::launch::<WgpuRuntime>(
            &self.ctx.client,
            CubeCount::Static(gx, gy, 1),
            CubeDim::new_1d(geom::ELEMENT_CUBE_DIM),
            array_arg(&aabb_h, aabb_len),
            array_arg(&rays_h, flat_rays.len()),
            array_arg(&validity_h, validity.len()),
            array_arg(&mask_h, mask_words),
            gx,
            n_elements,
            trunc,
            half_voxel,
        );
        let aabbs = self.ctx.read_f32s(aabb_h)?;
        let rollback_ids = self.marks_from_aabbs(map, obs, &aabbs, stats)?;

        let (n_blocks, ids, words, origins) = self
            .assemble_blocks(map)
            .map_err(|error| rollback_failed_update(map, &rollback_ids, error))?;
        if ids.is_empty() {
            return Ok(());
        }
        let (blocks_h, ids_h, stats_words, stats_h) = self
            .stage_update(&words, &origins, ids.len(), "ray update counters")
            .map_err(|error| rollback_failed_update(map, &rollback_ids, error))?;
        let (gx, gy) = geom::cube_grid(n_blocks);
        update_rays_kernel::launch::<WgpuRuntime>(
            &self.ctx.client,
            CubeCount::Static(gx, gy, 1),
            CubeDim::new_1d(geom::THREADS_PER_BLOCK_IMAGE),
            array_arg(&blocks_h, words.len()),
            array_arg(&stats_h, stats_words.len()),
            array_arg(&ids_h, origins.len()),
            array_arg(&rays_h, flat_rays.len()),
            array_arg(&validity_h, validity.len()),
            array_arg(&mask_h, mask_words),
            gx,
            n_blocks,
            n_elements,
            trunc,
            voxel_size,
            half_voxel,
            u32::from(self.params.w_provider),
            u32::from(self.params.w_max),
            u32::from(bit),
        );
        self.commit_blocks(map, obs, &ids, &rollback_ids, blocks_h, stats_h, stats)
    }

    #[allow(clippy::too_many_arguments)]
    fn integrate_depth(
        &mut self,
        map: &mut Map,
        obs: &GeometryObs,
        depth: &Buf<f32>,
        intrinsics: &Intrinsics,
        view: &Pose<Sensor, World>,
        bit: u8,
        mask: &layout::MaskUpload,
        stats: &mut IntegrateStats,
    ) -> Result<(), GpuError> {
        let width = intrinsics.width() as usize;
        let height = intrinsics.height() as usize;
        let expected_depth = width.checked_mul(height).ok_or(GpuError::Allocation {
            what: "depth image elements",
        })?;
        if depth.len() != expected_depth {
            return Err(IntegrateError::MalformedEvidence {
                what: "depth buffer length != width * height",
            }
            .into());
        }
        if obs.validity.len() != depth.len() {
            return Err(IntegrateError::MalformedEvidence {
                what: "validity length != depth buffer length",
            }
            .into());
        }
        let n = depth.len();
        if n == 0 {
            return Ok(());
        }
        let n_elements = launch_count(n, "depth count", self.element_launch_limit())?;
        let aabb_len = launch_len(n, 8, "depth AABB slots", self.element_launch_limit())?;
        launch_count(
            n.div_ceil(32).max(1),
            "validity bitset",
            self.element_launch_limit(),
        )?;
        // Bounded fallible copy: the runtime takes ownership of upload bytes.
        let mut mask_bytes = Vec::new();
        mask_bytes
            .try_reserve_exact(mask.bytes().len())
            .map_err(|_| GpuError::Allocation {
                what: "mask staging bytes",
            })?;
        mask_bytes.extend_from_slice(mask.bytes());
        let mask_h = self
            .ctx
            .client
            .create(cubecl::bytes::Bytes::from_bytes_vec(mask_bytes));
        let mask_words = mask.bytes().len() / 4;
        let trunc = map.truncation_distance();
        let voxel_size = map.voxel_size();
        let validity = validity_words(&obs.validity, n)?;
        let s2w = pose_matrix(view);
        let w2s = pose_matrix(&view.inverse());
        let depth_h = self.ctx.upload_f32s(depth.as_slice())?;
        let validity_h = self.ctx.upload_words(&validity)?;
        let s2w_h = self.ctx.upload_f32s(&s2w)?;
        let w2s_h = self.ctx.upload_f32s(&w2s)?;

        let aabb = zeroed_vec(aabb_len, 0.0_f32, "depth AABB slots")?;
        let aabb_h = self.ctx.upload_f32s(&aabb)?;
        let cubes = n_elements.div_ceil(geom::ELEMENT_CUBE_DIM);
        let (gx, gy) = geom::cube_grid(cubes);
        #[allow(clippy::cast_possible_truncation)] // intrinsics fit f32 for any real sensor
        mark_depth_kernel::launch::<WgpuRuntime>(
            &self.ctx.client,
            CubeCount::Static(gx, gy, 1),
            CubeDim::new_1d(geom::ELEMENT_CUBE_DIM),
            array_arg(&aabb_h, aabb_len),
            array_arg(&depth_h, n),
            array_arg(&validity_h, validity.len()),
            array_arg(&s2w_h, 12),
            array_arg(&mask_h, mask_words),
            gx,
            n_elements,
            intrinsics.width(),
            intrinsics.fx() as f32,
            intrinsics.fy() as f32,
            intrinsics.cx() as f32,
            intrinsics.cy() as f32,
            trunc,
        );
        let aabbs = self.ctx.read_f32s(aabb_h)?;
        let rollback_ids = self.marks_from_aabbs(map, obs, &aabbs, stats)?;

        let (n_blocks, ids, words, origins) = self
            .assemble_blocks(map)
            .map_err(|error| rollback_failed_update(map, &rollback_ids, error))?;
        if ids.is_empty() {
            return Ok(());
        }
        let (blocks_h, ids_h, stats_words, stats_h) = self
            .stage_update(&words, &origins, ids.len(), "depth update counters")
            .map_err(|error| rollback_failed_update(map, &rollback_ids, error))?;
        let (gx, gy) = geom::cube_grid(n_blocks);
        #[allow(clippy::cast_possible_truncation)] // intrinsics fit f32 for any real sensor
        update_depth_kernel::launch::<WgpuRuntime>(
            &self.ctx.client,
            CubeCount::Static(gx, gy, 1),
            CubeDim::new_1d(geom::THREADS_PER_BLOCK_IMAGE),
            array_arg(&blocks_h, words.len()),
            array_arg(&stats_h, stats_words.len()),
            array_arg(&ids_h, origins.len()),
            array_arg(&depth_h, n),
            array_arg(&validity_h, validity.len()),
            array_arg(&w2s_h, 12),
            array_arg(&s2w_h, 12),
            array_arg(&mask_h, mask_words),
            gx,
            n_blocks,
            intrinsics.width(),
            intrinsics.height(),
            intrinsics.fx() as f32,
            intrinsics.fy() as f32,
            intrinsics.cx() as f32,
            intrinsics.cy() as f32,
            trunc,
            voxel_size,
            u32::from(self.params.w_provider),
            u32::from(self.params.w_max),
            u32::from(bit),
        );
        self.commit_blocks(map, obs, &ids, &rollback_ids, blocks_h, stats_h, stats)
    }

    /// Runs the i64 conformance kernel on `lanes` lanes and returns the
    /// device output (the gated test compares it against
    /// [`i64_conformance_reference`]).
    ///
    /// # Errors
    ///
    /// [`GpuError::Device`] when the readback fails.
    pub fn run_i64_conformance(&self, lanes: u32) -> Result<Vec<u32>, GpuError> {
        let lane_count = usize::try_from(lanes).map_err(|_| GpuError::Allocation {
            what: "conformance input words",
        })?;
        let mut data = reserved_vec(lane_count, "conformance input words")?;
        data.extend(0..lanes);
        let handle = self.ctx.upload_words(&data)?;
        let cubes = lanes.div_ceil(geom::ELEMENT_CUBE_DIM);
        let (gx, gy) = geom::cube_grid(cubes.max(1));
        i64_conformance_kernel::launch::<WgpuRuntime>(
            &self.ctx.client,
            CubeCount::Static(gx, gy, 1),
            CubeDim::new_1d(geom::ELEMENT_CUBE_DIM),
            array_arg(&handle, data.len()),
            lanes,
        );
        self.ctx.read_words(handle)
    }
}

/// The same world-frame rejection rule as the CPU integrator.
fn require_world_frame(frame: &FrameRef) -> Result<(), IntegrateError> {
    if frame.instance == FrameInstance::World {
        Ok(())
    } else {
        Err(IntegrateError::UnsupportedEvidence {
            what: "evidence frame is not World; frame resolution through the pose seam \
                   is unsupported",
        })
    }
}

/// Removes only blocks created for the failed observation and returns its
/// original failure. Existing map blocks remain untouched.
fn rollback_failed_update(map: &mut Map, rollback_ids: &[BlockId], error: GpuError) -> GpuError {
    for &id in rollback_ids {
        map.remove(id);
    }
    error
}

fn validate_readback_sizes(
    map: &mut Map,
    ids: &[BlockId],
    rollback_ids: &[BlockId],
    words: &[u32],
    counters: &[u32],
) -> Result<(), GpuError> {
    let Some(expected_words) = ids.len().checked_mul(layout::WORDS_PER_BLOCK_IMAGE) else {
        return Err(rollback_failed_update(
            map,
            rollback_ids,
            GpuError::Allocation {
                what: "block image readback size",
            },
        ));
    };
    let Some(expected_counters) = ids
        .len()
        .checked_mul(geom::THREADS_PER_BLOCK_IMAGE as usize * 2)
    else {
        return Err(rollback_failed_update(
            map,
            rollback_ids,
            GpuError::Allocation {
                what: "update counter readback size",
            },
        ));
    };
    if words.len() != expected_words || counters.len() != expected_counters {
        return Err(rollback_failed_update(
            map,
            rollback_ids,
            GpuError::Device {
                what: "readback size mismatch".into(),
            },
        ));
    }
    Ok(())
}

/// Enumerates every block overlapping the world AABB `[lo, hi]` into
/// `out` — the host half of the mark phase, the same lattice arithmetic
/// as the CPU mark pass (`⌊·/edge⌋` in `f64`, the
/// [`MARK_LATTICE_HALF_BLOCKS`] mark lattice, [`MAX_MARK_SPAN_BLOCKS`] per
/// axis and in total). Returns `false` when the AABB is
/// degenerate (caller counts it). Bounds are NOT checked here — compact
/// rejects and counts out-of-bounds ids, exactly the documented seam.
fn enumerate_aabb_blocks(
    map: &Map,
    lo: [f64; 3],
    hi: [f64; 3],
    out: &mut Vec<BlockId>,
) -> Result<bool, GpuError> {
    let edge = f64::from(map.voxel_size()) * f64::from(VOXELS_PER_SIDE);
    let mut b_lo = [0_i64; 3];
    let mut b_hi = [0_i64; 3];
    for axis in 0..3 {
        let l = (lo[axis] / edge).floor();
        let h = (hi[axis] / edge).floor();
        if !(l.is_finite() && h.is_finite()) {
            return Ok(false);
        }
        if !(-9.0e18..=9.0e18).contains(&l) || !(-9.0e18..=9.0e18).contains(&h) {
            return Ok(false);
        }
        #[allow(clippy::cast_possible_truncation)] // range-checked above
        {
            b_lo[axis] = l as i64;
            b_hi[axis] = h as i64;
        }
        // Lattice check first (the CPU mark lattice, inside i32), so the
        // span subtraction below cannot overflow.
        let lattice = -MARK_LATTICE_HALF_BLOCKS..MARK_LATTICE_HALF_BLOCKS;
        if !lattice.contains(&b_lo[axis])
            || !lattice.contains(&b_hi[axis])
            || b_lo[axis] > b_hi[axis]
            || b_hi[axis] - b_lo[axis] >= MAX_MARK_SPAN_BLOCKS
        {
            return Ok(false);
        }
    }
    // The CPU mark pass's total cap; the device path never carves, so the
    // CPU's piecewise carved marking has no counterpart here.
    let mut total = 1_i64;
    for axis in 0..3 {
        let Some(span) = b_hi[axis]
            .checked_sub(b_lo[axis])
            .and_then(|delta| delta.checked_add(1))
        else {
            return Ok(false);
        };
        let Some(product) = total.checked_mul(span) else {
            return Ok(false);
        };
        total = product;
    }
    if total > MAX_MARK_SPAN_BLOCKS {
        return Ok(false);
    }
    let count = usize::try_from(total).map_err(|_| GpuError::Allocation {
        what: "marked block ids",
    })?;
    out.try_reserve(count).map_err(|_| GpuError::Allocation {
        what: "marked block ids",
    })?;
    for bz in b_lo[2]..=b_hi[2] {
        for by in b_lo[1]..=b_hi[1] {
            for bx in b_lo[0]..=b_hi[0] {
                #[allow(clippy::cast_possible_truncation)] // mark lattice ⊂ i32, checked above
                out.push(BlockId::new(bx as i32, by as i32, bz as i32));
            }
        }
    }
    Ok(true)
}

// Compile-time guard: VOXELS_PER_BLOCK is the layout the kernels hardcode.
const _: () = assert!(VOXELS_PER_BLOCK == 512);
const _: () = assert!(VOXELS_PER_SIDE == 8);

#[cfg(test)]
mod tests {
    use super::*;
    use auga_core::map::MapParams;

    #[derive(Clone, Copy)]
    enum Driver {
        Points,
        Rays,
        Depth,
    }

    impl Driver {
        fn observation(self) -> GeometryObs {
            use auga_bench::analytic::{
                EvidenceCtx, InclinedPlane, SampleRegion, SigmaModel, generate,
            };
            use auga_core::{PositiveFinite, ProviderId, Rotation, SourceId, Timestamp};

            let sigma = SigmaModel::truth().expect("valid uncertainty");
            let ctx = EvidenceCtx {
                provider: ProviderId::new(1),
                stamp: Timestamp::from_nanos(2),
                frame: sigma.frame_uncertainty().expect("valid frame uncertainty"),
                sigma,
            };
            let scene = InclinedPlane::new(0.08, -0.05, 0.25).expect("non-vacuous plane");
            let region = SampleRegion::new(0.05, 0.15, 0.05, 0.15).expect("valid region");
            match self {
                Self::Points => generate::oriented_points(&scene, &ctx, &region, 2, 32),
                Self::Rays => {
                    generate::free_space_rays(&scene, &ctx, [0.25, 0.1, 1.25], &region, 2, 32)
                }
                Self::Depth => {
                    let intrinsics = Intrinsics::new(
                        2,
                        1,
                        PositiveFinite::new(2.0).expect("positive focal length"),
                        PositiveFinite::new(1.0).expect("positive focal length"),
                        1.0,
                        0.5,
                    )
                    .expect("valid intrinsics");
                    let rotation =
                        Rotation::from_axis_angle([1.0, 0.0, 0.0], core::f64::consts::PI)
                            .expect("unit axis");
                    let view = Pose::from_parts(SourceId::new(1), (), [0.25, 0.1, 1.25], rotation)
                        .expect("finite pose");
                    generate::depth_map(&scene, &ctx, &intrinsics, &view, 10.0)
                }
            }
            .expect("valid observation")
        }

        fn count_name(self) -> &'static str {
            match self {
                Self::Points => "point count",
                Self::Rays => "ray count",
                Self::Depth => "depth count",
            }
        }

        fn counters_name(self) -> &'static str {
            match self {
                Self::Points => "point update counters",
                Self::Rays => "ray update counters",
                Self::Depth => "depth update counters",
            }
        }
    }

    enum DriverFault {
        ElementLimit,
        BlockLimit,
        StageUpdate,
    }

    /// Exercises the public dispatch and actual mark/assemble/stage wiring.
    /// The pure helper tests below remain independent boundary evidence.
    fn assert_driver_failure_is_atomic(driver: Driver, fault: DriverFault) {
        let ctx = match GpuContext::new() {
            Ok(ctx) => {
                println!("gpu test device: {}", ctx.adapter());
                ctx
            }
            Err(GpuError::Unavailable { reason }) => {
                println!("SKIP (gpu unavailable): {reason}");
                return;
            }
            Err(e) => {
                println!("SKIP (gpu probe failed): {e}");
                return;
            }
        };
        let mut gpu = GpuIntegrator::new(
            ctx,
            IntegratorParams {
                w_max: 64,
                w_provider: 1,
            },
        )
        .expect("valid params");
        let mut map = Map::new(MapParams {
            voxel_size: 0.025,
            truncation_voxels: 4.0,
            block_capacity: 4096,
            bounds: None,
        })
        .expect("valid map params");
        // One participating block and one unrelated block; both contain
        // non-default voxel fields and observation metadata to preserve.
        // Free-space rays never allocate, so their fixture also seeds the
        // blocks along the ray column for the update pass to touch.
        let ray_column = (0..=1).flat_map(|x| (0..=6).map(move |z| BlockId::new(x, 0, z)));
        let seeds = [BlockId::new(0, 0, 1), BlockId::new(20, 20, 20)]
            .into_iter()
            .chain(ray_column.filter(|_| matches!(driver, Driver::Rays)))
            .collect::<Vec<_>>();
        for id in seeds {
            let stamp = auga_core::Timestamp::from_nanos(1);
            map.allocate(id, stamp).expect("seed block");
            map.record_observation(id, stamp);
            let voxel = auga_core::map::Voxel {
                sdf: 123,
                weight: 2,
                m2: 7,
                rgb: [11, 22, 33],
                sources: 1,
            };
            map.block_mut(id).expect("seed block exists").set_voxel(
                auga_core::map::VoxelIndex::from_linear(0).expect("valid voxel index"),
                voxel,
            );
        }
        let before = map
            .iter_sorted()
            .map(|(id, meta, block)| (id, *meta, block.clone()))
            .collect::<Vec<_>>();
        let obs = driver.observation();
        match fault {
            DriverFault::ElementLimit => gpu.test_faults.element_launch_limit = 1,
            DriverFault::BlockLimit => gpu.test_faults.block_launch_limit = 1,
            DriverFault::StageUpdate => gpu.test_faults.fail_stage_update_once = true,
        }

        let result = gpu.integrate(&mut map, &obs);
        match fault {
            DriverFault::ElementLimit => assert_eq!(
                result,
                Err(GpuError::LaunchTooLarge {
                    what: driver.count_name(),
                    len: 2,
                }),
                "the driver's element check must refuse before mark allocation"
            ),
            DriverFault::BlockLimit => {
                // The check counts the allocated candidates — blocks the mark
                // pass allocated (points, depth; rolled back by now) or seeded
                // blocks the rays reach (rays never allocate) — so the count
                // is only known inside the driver. A single reached block
                // passes the count limit of 1 and is refused by its image
                // words instead; both come from `block_launch_count`.
                assert!(
                    matches!(
                        result,
                        Err(GpuError::LaunchTooLarge {
                            what: "block count",
                            len,
                        }) if len > 1 && len <= gpu.candidates.len()
                    ) || matches!(
                        result,
                        Err(GpuError::LaunchTooLarge {
                            what: "block image words",
                            len,
                        }) if len == layout::WORDS_PER_BLOCK_IMAGE
                    ),
                    "assemble_blocks must check the allocated candidate count: {result:?}"
                );
            }
            DriverFault::StageUpdate => {
                assert_eq!(
                    result,
                    Err(GpuError::Allocation {
                        what: driver.counters_name(),
                    })
                );
                assert!(
                    !gpu.test_faults.fail_stage_update_once,
                    "the driver must reach and consume the one-shot stage fault"
                );
            }
        }
        assert_eq!(
            map.iter_sorted()
                .map(|(id, meta, block)| (id, *meta, block.clone()))
                .collect::<Vec<_>>(),
            before,
            "driver refusal must preserve every block, voxel field and metadata field"
        );

        gpu.test_faults.element_launch_limit = u32::MAX;
        gpu.test_faults.block_launch_limit = u32::MAX;
        // Do not reset the stage fault: successful retry proves it fired once.
        gpu.integrate(&mut map, &obs).expect("fault-free retry");
        if matches!(driver, Driver::Rays) {
            // Rays only carve allocated blocks: the retry must change them.
            assert_ne!(
                map.iter_sorted()
                    .map(|(id, meta, block)| (id, *meta, block.clone()))
                    .collect::<Vec<_>>(),
                before,
                "fixture rays must update seeded blocks, making a skipped refusal observable"
            );
        } else {
            assert!(
                map.len() > before.len(),
                "fixture must allocate new blocks, making missing rollback observable"
            );
        }
    }

    #[test]
    fn gpu_points_element_limit_preserves_map() {
        assert_driver_failure_is_atomic(Driver::Points, DriverFault::ElementLimit);
    }

    #[test]
    fn gpu_rays_element_limit_preserves_map() {
        assert_driver_failure_is_atomic(Driver::Rays, DriverFault::ElementLimit);
    }

    #[test]
    fn gpu_depth_element_limit_preserves_map() {
        assert_driver_failure_is_atomic(Driver::Depth, DriverFault::ElementLimit);
    }

    #[test]
    fn gpu_points_block_limit_rolls_back_map() {
        assert_driver_failure_is_atomic(Driver::Points, DriverFault::BlockLimit);
    }

    #[test]
    fn gpu_rays_block_limit_rolls_back_map() {
        assert_driver_failure_is_atomic(Driver::Rays, DriverFault::BlockLimit);
    }

    #[test]
    fn gpu_depth_block_limit_rolls_back_map() {
        assert_driver_failure_is_atomic(Driver::Depth, DriverFault::BlockLimit);
    }

    #[test]
    fn gpu_points_stage_failure_rolls_back_map() {
        assert_driver_failure_is_atomic(Driver::Points, DriverFault::StageUpdate);
    }

    #[test]
    fn gpu_rays_stage_failure_rolls_back_map() {
        assert_driver_failure_is_atomic(Driver::Rays, DriverFault::StageUpdate);
    }

    #[test]
    fn gpu_depth_stage_failure_rolls_back_map() {
        assert_driver_failure_is_atomic(Driver::Depth, DriverFault::StageUpdate);
    }

    // Boundary-only tests: no >4G-element host allocation or device is needed.
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn launch_count_checks_u32_boundary() {
        let max = usize::try_from(u32::MAX).expect("64-bit usize");
        assert_eq!(launch_count(max, "elements", u32::MAX), Ok(u32::MAX));
        let error = GpuError::LaunchTooLarge {
            what: "elements",
            len: max + 1,
        };
        assert_eq!(
            launch_count(max + 1, "elements", u32::MAX),
            Err(error.clone())
        );
        assert_eq!(
            error.to_string(),
            "GPU launch too large for elements: 4294967296 exceeds u32::MAX"
        );
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn flattened_launch_lengths_check_each_multiplier() {
        let max = usize::try_from(u32::MAX).expect("64-bit usize");
        // vec3 points/normals/origins, ray endpoints, AABBs, block images,
        // and both planes of per-block counters, respectively.
        for factor in [3, 6, 8, 1280, 256] {
            let limit = max / factor;
            assert_eq!(
                launch_len(limit, factor, "buffer", u32::MAX),
                Ok(limit * factor)
            );
            assert_eq!(
                launch_len(limit + 1, factor, "buffer", u32::MAX),
                Err(GpuError::LaunchTooLarge {
                    what: "buffer",
                    len: (limit + 1) * factor,
                })
            );
        }
        assert!(matches!(
            launch_len(usize::MAX, 8, "buffer", u32::MAX),
            Err(GpuError::Allocation { what: "buffer" })
        ));
        // This is the validity bitset length checked before each upload.
        assert_eq!(
            launch_count(max.div_ceil(32), "validity bitset", u32::MAX),
            Ok(134_217_728)
        );
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn block_launch_decision_checks_count_and_flattened_buffers() {
        let max = usize::try_from(u32::MAX).expect("64-bit usize");
        assert_eq!(block_launch_count(0, u32::MAX), Ok(0));
        assert_eq!(block_launch_count(1, u32::MAX), Ok(1));
        // Independent literal: the device block image contains 1280 words.
        let limit = max / 1280;
        assert_eq!(block_launch_count(limit, u32::MAX), Ok(3_355_443));
        assert_eq!(
            block_launch_count(limit + 1, u32::MAX),
            Err(GpuError::LaunchTooLarge {
                what: "block image words",
                len: (limit + 1) * 1280,
            })
        );
        assert_eq!(
            block_launch_count(max + 1, u32::MAX),
            Err(GpuError::LaunchTooLarge {
                what: "block count",
                len: max + 1,
            })
        );
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn oversized_block_launch_rolls_back_new_blocks() {
        let mut map = Map::new(MapParams {
            voxel_size: 0.025,
            truncation_voxels: 4.0,
            block_capacity: 2,
            bounds: None,
        })
        .expect("valid map params");
        let stamp = auga_core::Timestamp::from_nanos(1);
        let existing = BlockId::new(0, 0, 0);
        let new_candidate = BlockId::new(1, 0, 0);
        map.allocate(existing, stamp).expect("existing block");
        map.record_observation(existing, stamp);
        let before = map
            .iter_sorted()
            .map(|(id, meta, block)| (id, *meta, block.clone()))
            .collect::<Vec<_>>();
        map.allocate(new_candidate, stamp).expect("new candidate");

        // Inject only the count: allocating millions of blocks is unnecessary.
        // The drivers apply this same rollback to assemble_blocks' refusal.
        let max = usize::try_from(u32::MAX).expect("64-bit usize");
        let result = block_launch_count(max / 1280 + 1, u32::MAX)
            .map_err(|error| rollback_failed_update(&mut map, &[new_candidate], error));

        assert!(matches!(result, Err(GpuError::LaunchTooLarge { .. })));
        assert_eq!(
            map.iter_sorted()
                .map(|(id, meta, block)| (id, *meta, block.clone()))
                .collect::<Vec<_>>(),
            before
        );
        assert!(map.block(new_candidate).is_none());
    }

    #[test]
    fn checked_input_allocation_size_rejects_overflow() {
        assert!(matches!(
            checked_len(usize::MAX, 2, "test size"),
            Err(GpuError::Allocation { what: "test size" })
        ));
        assert_eq!(checked_len(7, 3, "test size"), Ok(21));
    }

    #[test]
    fn gpu_allocation_error_names_the_buffer() {
        let error = GpuError::Allocation {
            what: "point AABB slots",
        };
        assert_eq!(
            error.to_string(),
            "GPU host allocation failed for point AABB slots"
        );
    }

    #[test]
    fn failed_update_readback_removes_only_new_candidate_blocks() {
        let mut map = Map::new(MapParams {
            voxel_size: 0.025,
            truncation_voxels: 4.0,
            block_capacity: 3,
            bounds: None,
        })
        .expect("valid map params");
        let stamp = auga_core::Timestamp::from_nanos(1);
        let existing = BlockId::new(0, 0, 0);
        let new_a = BlockId::new(1, 0, 0);
        let new_b = BlockId::new(2, 0, 0);
        map.allocate(existing, stamp).expect("existing block");
        map.allocate(new_a, stamp).expect("new candidate");
        map.allocate(new_b, stamp).expect("new candidate");

        let error = rollback_failed_update(
            &mut map,
            &[new_a, new_b],
            GpuError::Device {
                what: "injected readback failure".into(),
            },
        );

        assert!(matches!(error, GpuError::Device { .. }));
        assert!(map.block(existing).is_some(), "pre-existing block survives");
        assert!(map.block(new_a).is_none(), "first new candidate removed");
        assert!(map.block(new_b).is_none(), "second new candidate removed");
    }

    #[test]
    fn invalid_update_readback_size_removes_new_candidate_blocks() {
        let mut map = Map::new(MapParams {
            voxel_size: 0.025,
            truncation_voxels: 4.0,
            block_capacity: 2,
            bounds: None,
        })
        .expect("valid map params");
        let stamp = auga_core::Timestamp::from_nanos(1);
        let existing = BlockId::new(0, 0, 0);
        let new_candidate = BlockId::new(1, 0, 0);
        map.allocate(existing, stamp).expect("existing block");
        map.allocate(new_candidate, stamp).expect("new candidate");

        let result = validate_readback_sizes(
            &mut map,
            &[existing, new_candidate],
            &[new_candidate],
            &[],
            &[],
        );

        assert!(matches!(
            result,
            Err(GpuError::Device { what }) if what == "readback size mismatch"
        ));
        assert!(map.block(existing).is_some(), "pre-existing block survives");
        assert!(map.block(new_candidate).is_none(), "new candidate removed");
    }
}
