//! The voxel block: 8³ voxels of TSDF state, plus per-block metadata.

use crate::time::Timestamp;

use super::index::{VOXELS_PER_BLOCK, VoxelIndex};

/// The stored fixed-point range of a normalised signed distance: an sdf of
/// `+truncation` encodes as `+SDF_FIXED_ONE`, `−truncation` as
/// `−SDF_FIXED_ONE`.
///
/// The encoding is symmetric: `i16::MIN` (−32768) is never produced by
/// [`sdf_to_fixed`] and decodes as −1.0 (i.e. `−truncation`) in
/// [`sdf_from_fixed`].
pub const SDF_FIXED_ONE: i16 = i16::MAX;

/// Encodes a signed distance in metres as fixed-point `i16`, normalised by
/// the truncation distance.
///
/// Convention: `stored = round(clamp(d / truncation, −1, +1) · 32767)`.
/// Distances beyond the truncation band **saturate** at ±[`SDF_FIXED_ONE`];
/// they are representable inputs, not errors. Returns `None` — checked, not
/// panicking — when `d` is not finite or `truncation` is not finite and
/// positive.
///
/// ```
/// use auga_core::map::{sdf_to_fixed, SDF_FIXED_ONE};
/// let trunc = 0.08_f32; // metres
/// assert_eq!(sdf_to_fixed(0.0, trunc), Some(0));
/// assert_eq!(sdf_to_fixed(trunc, trunc), Some(SDF_FIXED_ONE));
/// assert_eq!(sdf_to_fixed(10.0 * trunc, trunc), Some(SDF_FIXED_ONE));
/// assert_eq!(sdf_to_fixed(-10.0 * trunc, trunc), Some(-SDF_FIXED_ONE));
/// assert_eq!(sdf_to_fixed(f32::NAN, trunc), None);
/// assert_eq!(sdf_to_fixed(0.0, 0.0), None);
/// ```
#[must_use]
pub fn sdf_to_fixed(d: f32, truncation: f32) -> Option<i16> {
    if !d.is_finite() || !(truncation.is_finite() && truncation > 0.0) {
        return None;
    }
    let normalised = (f64::from(d) / f64::from(truncation)).clamp(-1.0, 1.0);
    // In [-32767.0, +32767.0] after the clamp, so the cast is lossless in
    // range; `round` breaks ties away from zero (irrelevant to saturation).
    Some((normalised * f64::from(SDF_FIXED_ONE)).round() as i16)
}

/// Decodes a fixed-point sdf back to metres for the given truncation
/// distance.
///
/// Inverse of [`sdf_to_fixed`] up to quantisation (one part in 32767 of the
/// truncation band) plus the `f32` rounding of the result. For a normal
/// `truncation` that rounding is far below one step. A subnormal
/// `truncation`, which [`MapParams`](crate::map::MapParams) admits, leaves
/// only the subnormal grid (2⁻¹⁴⁹ m apart), so a decoded value can differ
/// from the encoded distance by more than one step: at
/// `truncation = f32::from_bits(1)` every code decodes to `0` or
/// `±truncation`. The unused code point `i16::MIN` decodes to
/// `−truncation`, keeping the mapping total. Returns `None` when
/// `truncation` is not finite and positive.
///
/// ```
/// use auga_core::map::{sdf_from_fixed, sdf_to_fixed, SDF_FIXED_ONE};
/// let trunc = 0.08_f32;
/// assert_eq!(sdf_from_fixed(SDF_FIXED_ONE, trunc), Some(trunc));
/// assert_eq!(sdf_from_fixed(i16::MIN, trunc), Some(-trunc));
/// let d = 0.031_f32;
/// let round_trip = sdf_from_fixed(sdf_to_fixed(d, trunc).unwrap(), trunc).unwrap();
/// assert!((round_trip - d).abs() <= trunc / 32767.0);
/// ```
#[must_use]
pub fn sdf_from_fixed(v: i16, truncation: f32) -> Option<f32> {
    if !(truncation.is_finite() && truncation > 0.0) {
        return None;
    }
    let normalised = (f64::from(v) / f64::from(SDF_FIXED_ONE)).clamp(-1.0, 1.0);
    Some((normalised * f64::from(truncation)) as f32)
}

/// One voxel's stored state. [`VoxelBlock`] stores these fields in
/// field-major arrays rather than as an array of `Voxel` values.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Voxel {
    /// Signed distance, fixed-point normalised by the truncation distance
    /// (see [`sdf_to_fixed`]). Meaningless while `weight == 0`.
    pub sdf: i16,
    /// Accumulated fusion weight `W`. `0` = never observed.
    pub weight: u16,
    /// Welford `M2` accumulator (per-voxel variance source). Packing as
    /// `u16` remains provisional until a benchmark validates its
    /// precision; fusion defines the scaling convention.
    pub m2: u16,
    /// RGB colour estimate.
    pub rgb: [u8; 3],
    /// Bitmask of provider indices that contributed to this voxel.
    pub sources: u8,
}

/// A block of 8³ = 512 voxels in field-major (structure-of-arrays) layout —
/// 10 bytes of per-voxel state.
///
/// Per-voxel access
/// goes through [`VoxelIndex`], whose construction guarantees the offset is
/// in range, so no access here can panic.
///
/// A freshly created block is entirely *unobserved*: every field zero,
/// `weight == 0` marking the sdf as meaningless.
///
/// ```
/// use auga_core::map::{Voxel, VoxelBlock, VoxelIndex};
/// let mut b = VoxelBlock::default();
/// let vi = VoxelIndex::new(1, 2, 3).unwrap();
/// assert_eq!(b.voxel(vi), Voxel::default());
/// b.set_voxel(vi, Voxel { sdf: -5, weight: 2, ..Voxel::default() });
/// assert_eq!(b.voxel(vi).sdf, -5);
/// assert_eq!(b.sdf()[vi.linear()], -5);
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct VoxelBlock {
    sdf: [i16; VOXELS_PER_BLOCK],
    weight: [u16; VOXELS_PER_BLOCK],
    m2: [u16; VOXELS_PER_BLOCK],
    rgb: [[u8; 3]; VOXELS_PER_BLOCK],
    sources: [u8; VOXELS_PER_BLOCK],
}

impl Default for VoxelBlock {
    /// An entirely unobserved block (all fields zero, all weights zero).
    fn default() -> Self {
        Self {
            sdf: [0; VOXELS_PER_BLOCK],
            weight: [0; VOXELS_PER_BLOCK],
            m2: [0; VOXELS_PER_BLOCK],
            rgb: [[0; 3]; VOXELS_PER_BLOCK],
            sources: [0; VOXELS_PER_BLOCK],
        }
    }
}

impl VoxelBlock {
    // `VoxelIndex::linear()` is < 512 by type invariant; the additional
    // `& (VOXELS_PER_BLOCK - 1)` mask makes each array access structurally
    // panic-free at zero cost.

    /// Reads one voxel's state.
    #[must_use]
    pub fn voxel(&self, vi: VoxelIndex) -> Voxel {
        let i = vi.linear() & (VOXELS_PER_BLOCK - 1);
        Voxel {
            sdf: self.sdf[i],
            weight: self.weight[i],
            m2: self.m2[i],
            rgb: self.rgb[i],
            sources: self.sources[i],
        }
    }

    /// Writes one voxel's state.
    pub fn set_voxel(&mut self, vi: VoxelIndex, v: Voxel) {
        let i = vi.linear() & (VOXELS_PER_BLOCK - 1);
        self.sdf[i] = v.sdf;
        self.weight[i] = v.weight;
        self.m2[i] = v.m2;
        self.rgb[i] = v.rgb;
        self.sources[i] = v.sources;
    }

    /// The fixed-point sdf array, x-fastest linear order (see
    /// [`VoxelIndex::linear`]). Read-only: mutation goes through
    /// [`VoxelBlock::set_voxel`].
    #[must_use]
    pub fn sdf(&self) -> &[i16; VOXELS_PER_BLOCK] {
        &self.sdf
    }

    /// The fusion-weight array, x-fastest linear order.
    #[must_use]
    pub fn weight(&self) -> &[u16; VOXELS_PER_BLOCK] {
        &self.weight
    }

    /// The Welford `M2` array, x-fastest linear order.
    #[must_use]
    pub fn m2(&self) -> &[u16; VOXELS_PER_BLOCK] {
        &self.m2
    }

    /// The RGB array, x-fastest linear order.
    #[must_use]
    pub fn rgb(&self) -> &[[u8; 3]; VOXELS_PER_BLOCK] {
        &self.rgb
    }

    /// The provider-bitmask array, x-fastest linear order.
    #[must_use]
    pub fn sources(&self) -> &[u8; VOXELS_PER_BLOCK] {
        &self.sources
    }

    /// `true` while no voxel has ever been observed (every weight zero).
    #[must_use]
    pub fn is_unobserved(&self) -> bool {
        self.weight.iter().all(|&w| w == 0)
    }
}

/// Lifecycle state of an allocated block.
///
/// Allocated blocks currently have [`BlockState::Active`] state. The map
/// model does not implement eviction or streaming. `#[non_exhaustive]`
/// allows additional states without a breaking change.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BlockState {
    /// Resident and writable.
    #[default]
    Active,
}

/// Per-block (not per-voxel) metadata.
///
/// `last_update` is always supplied by the caller as a session
/// [`Timestamp`] — nothing in the map model reads a clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockMeta {
    /// Session time of the most recent update, as passed by the caller.
    pub last_update: Timestamp,
    /// Number of observations fused into this block (saturating).
    pub obs_count: u32,
    /// Lifecycle state.
    pub state: BlockState,
}

impl BlockMeta {
    /// Metadata for a block allocated at session time `t`: zero
    /// observations, [`BlockState::Active`].
    #[must_use]
    pub fn allocated_at(t: Timestamp) -> Self {
        Self {
            last_update: t,
            obs_count: 0,
            state: BlockState::default(),
        }
    }

    /// Records one observation at session time `t`: sets `last_update`
    /// and increments `obs_count`, saturating instead of wrapping.
    pub fn record_observation(&mut self, t: Timestamp) {
        self.last_update = t;
        self.obs_count = self.obs_count.saturating_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_point_saturates_at_the_edges() {
        let trunc = 0.08_f32;
        assert_eq!(sdf_to_fixed(f32::MAX, trunc), Some(SDF_FIXED_ONE));
        assert_eq!(sdf_to_fixed(f32::MIN, trunc), Some(-SDF_FIXED_ONE));
        assert_eq!(
            sdf_to_fixed(trunc * (1.0 + f32::EPSILON), trunc),
            Some(SDF_FIXED_ONE)
        );
        assert_eq!(
            sdf_to_fixed(f32::INFINITY, trunc),
            None,
            "non-finite is checked, not clamped"
        );
        assert_eq!(sdf_to_fixed(f32::NEG_INFINITY, trunc), None);
        assert_eq!(sdf_to_fixed(0.0, f32::INFINITY), None);
        assert_eq!(sdf_to_fixed(0.0, -1.0), None);
        assert_eq!(sdf_from_fixed(0, f32::NAN), None);
    }

    #[test]
    fn fixed_point_round_trip_error_is_one_lsb() {
        let trunc = 0.08_f32;
        let lsb = trunc / f32::from(SDF_FIXED_ONE);
        for d in [-0.08, -0.031, -1.0e-4, 0.0, 1.0e-4, 0.05, 0.08] {
            let v = sdf_to_fixed(d, trunc).expect("finite in-range input");
            let back = sdf_from_fixed(v, trunc).expect("valid truncation");
            assert!(
                (back - d).abs() <= lsb,
                "d={d}: encoded {v}, decoded {back}, err > 1 LSB ({lsb})"
            );
        }
    }

    #[test]
    fn i16_min_decodes_to_negative_truncation() {
        assert_eq!(sdf_from_fixed(i16::MIN, 0.08), Some(-0.08));
    }

    #[test]
    fn fixed_point_decode_rejects_non_positive_or_non_finite_truncation() {
        for truncation in [0.0, -0.08, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            assert_eq!(
                sdf_from_fixed(SDF_FIXED_ONE, truncation),
                None,
                "truncation must be finite and positive: {truncation}"
            );
        }
    }

    #[test]
    fn subnormal_truncation_decodes_on_the_subnormal_grid() {
        let truncation = f32::from_bits(1);
        assert!(truncation.is_subnormal());
        assert_eq!(sdf_to_fixed(0.0, truncation), Some(0));
        assert_eq!(sdf_from_fixed(SDF_FIXED_ONE, truncation), Some(truncation));
        // A quarter of the band lies below half the grid spacing: it decodes
        // to zero, more than one quantisation step from the encoded value.
        assert_eq!(sdf_from_fixed(SDF_FIXED_ONE / 4, truncation), Some(0.0));
    }

    #[test]
    fn voxel_view_round_trips_every_slot() {
        let mut b = VoxelBlock::default();
        assert!(b.is_unobserved());
        for l in 0..VOXELS_PER_BLOCK {
            let vi = VoxelIndex::from_linear(l).expect("l < 512 by loop bound");
            let v = Voxel {
                sdf: l as i16 - 256,
                weight: l as u16,
                m2: (l * 2) as u16,
                rgb: [l as u8, (l / 2) as u8, 7],
                sources: 0b101,
            };
            b.set_voxel(vi, v);
            assert_eq!(b.voxel(vi), v);
        }
        assert!(!b.is_unobserved());
    }

    #[test]
    fn obs_count_saturates() {
        let mut m = BlockMeta::allocated_at(Timestamp::ORIGIN);
        m.obs_count = u32::MAX;
        m.record_observation(Timestamp::from_nanos(5));
        assert_eq!(m.obs_count, u32::MAX);
        assert_eq!(m.last_update, Timestamp::from_nanos(5));
    }
}
