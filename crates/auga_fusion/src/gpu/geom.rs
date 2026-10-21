//! Two thread families exist:
//!
//! - **Voxel-parallel update kernels**: one cube of
//!   [`THREADS_PER_BLOCK_IMAGE`] = 128 units per block image; unit `q`
//!   owns voxel quad `q` — the 4 consecutive x-fastest linear voxels
//!   `4q .. 4q+4` (see [`layout`](super::layout) for why 4 is the
//!   ownership unit). The cube index is flattened over a 2-D grid because
//!   one grid axis caps at 65 535 cubes.
//! - **Element-parallel mark kernels**: flat 1-D threads of
//!   [`ELEMENT_CUBE_DIM`] = 256 units per cube over the element count,
//!   same 2-D grid flattening; thread `i` owns element `i`'s output slot
//!   (fixed-slot buffer — order-free, atomics-free).

use auga_core::map::VOXELS_PER_BLOCK;

/// Device threads (cube units) per block image: one per voxel quad.
pub const THREADS_PER_BLOCK_IMAGE: u32 = 128;

/// Voxels owned by one update thread (a *quad* of consecutive linear
/// indices — the word-tiling ownership unit of [`layout`](super::layout)).
pub const VOXELS_PER_THREAD: usize = 4;

/// Cube units per cube for element-parallel (mark) kernels.
pub const ELEMENT_CUBE_DIM: u32 = 256;

/// Hard wgpu limit on cubes per grid axis.
pub const MAX_CUBES_PER_AXIS: u32 = 65_535;

/// The first linear voxel index owned by update-thread unit `q` of a
/// block image (its quad is `first..first + VOXELS_PER_THREAD`).
#[must_use]
pub const fn quad_first_linear(q: u32) -> usize {
    (q as usize % (VOXELS_PER_BLOCK / VOXELS_PER_THREAD)) * VOXELS_PER_THREAD
}

/// Splits `cubes` over a 2-D grid `(x, y)` with `x·y ≥ cubes`,
/// `x ≤ 65 535`, and minimal `y = ceil(cubes / x)`. `cubes = 0` maps to
/// `(0, 0)` (callers never launch an empty grid). For `cubes > 0`, `x` is
/// capped at 65 535; `y` is at most 65 535 only when
/// `cubes ≤ 65 535²`. This helper accepts the full `u32` range, so larger
/// inputs produce `y > 65 535` and exceed the device grid-axis limit.
#[must_use]
pub fn cube_grid(cubes: u32) -> (u32, u32) {
    if cubes == 0 {
        return (0, 0);
    }
    let x = cubes.min(MAX_CUBES_PER_AXIS);
    (x, cubes.div_ceil(x))
}

/// The flattened cube index the kernels compute from their 2-D position:
/// `cube_y·grid_x + cube_x` — the block-image index for update kernels.
#[must_use]
pub const fn flattened_cube_index(cube_x: u32, cube_y: u32, grid_x: u32) -> usize {
    (cube_y as usize) * (grid_x as usize) + cube_x as usize
}

/// The global element index an element-parallel kernel thread computes:
/// flattened cube index × [`ELEMENT_CUBE_DIM`] + unit.
#[must_use]
pub const fn element_thread_index(cube_x: u32, cube_y: u32, grid_x: u32, unit: u32) -> usize {
    flattened_cube_index(cube_x, cube_y, grid_x) * ELEMENT_CUBE_DIM as usize + unit as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quads_tile_the_block_in_linear_order() {
        let mut covered = Vec::new();
        for q in 0..THREADS_PER_BLOCK_IMAGE {
            let first = quad_first_linear(q);
            covered.extend(first..first + VOXELS_PER_THREAD);
        }
        let expected: Vec<usize> = (0..VOXELS_PER_BLOCK).collect();
        assert_eq!(covered, expected);
    }

    /// Quad words never straddle owners: for every field element size the
    /// byte range of one quad is word-aligned (the no-collision property
    /// the kernel relies on).
    #[test]
    fn quad_byte_ranges_are_word_aligned_in_every_field() {
        for q in 0..THREADS_PER_BLOCK_IMAGE {
            let first = quad_first_linear(q);
            for elem_bytes in [2_usize, 2, 2, 3, 1] {
                let lo = first * elem_bytes;
                let hi = (first + VOXELS_PER_THREAD) * elem_bytes;
                assert_eq!(lo % 4, 0, "quad {q} field start misaligned");
                assert_eq!(hi % 4, 0, "quad {q} field end misaligned");
            }
        }
    }

    #[test]
    fn cube_grid_covers_and_respects_the_axis_cap() {
        for cubes in [0_u32, 1, 2, 127, 128, 65_535, 65_536, 200_000] {
            let (x, y) = cube_grid(cubes);
            if cubes == 0 {
                assert_eq!((x, y), (0, 0));
                continue;
            }
            assert!(x <= MAX_CUBES_PER_AXIS && y <= MAX_CUBES_PER_AXIS);
            let total = u64::from(x) * u64::from(y);
            assert!(total >= u64::from(cubes), "grid {x}×{y} < {cubes}");
            // Minimal y: one row fewer would not cover.
            assert!(u64::from(x) * u64::from(y - 1) < u64::from(cubes));
        }
    }

    /// The kernel-side flattening visits block images `0..n` exactly once
    /// each when the host iterates the same grid — index math identity
    /// between host and device.
    #[test]
    fn flattened_cube_indices_enumerate_blocks_exactly_once() {
        let n = 70_000_u32; // forces a 2-D grid
        let (gx, gy) = cube_grid(n);
        let mut seen = vec![0_u32; n as usize];
        for cy in 0..gy {
            for cx in 0..gx {
                let b = flattened_cube_index(cx, cy, gx);
                if b < n as usize {
                    seen[b] += 1;
                }
            }
        }
        assert!(seen.iter().all(|&c| c == 1));
    }

    #[test]
    fn element_thread_indices_are_dense_and_unique() {
        let elements = 1000_u32;
        let cubes = elements.div_ceil(ELEMENT_CUBE_DIM);
        let (gx, gy) = cube_grid(cubes);
        let mut seen = vec![0_u32; elements as usize];
        for cy in 0..gy {
            for cx in 0..gx {
                for unit in 0..ELEMENT_CUBE_DIM {
                    let i = element_thread_index(cx, cy, gx, unit);
                    if i < elements as usize {
                        seen[i] += 1;
                    }
                }
            }
        }
        assert!(seen.iter().all(|&c| c == 1));
    }

    /// A unit index past one block image wraps to the same quad of the
    /// image: 128 quads of 4 voxels tile 512 voxels, so unit `128·b + j`
    /// owns linear voxels `4j .. 4j + 4` and never addresses voxel ≥ 512.
    #[test]
    fn quad_index_wraps_per_block_image() {
        assert_eq!(quad_first_linear(128), 0);
        assert_eq!(quad_first_linear(129), 4);
        assert_eq!(quad_first_linear(255), 508);
        assert_eq!(quad_first_linear(256 + 5), 20);
        for q in 0..4 * THREADS_PER_BLOCK_IMAGE {
            let j = usize::try_from(q % 128).expect("small");
            assert_eq!(quad_first_linear(q), 4 * j, "unit {q}");
            assert!(quad_first_linear(q) + VOXELS_PER_THREAD <= 512, "unit {q}");
        }
    }
}
