//! Generic map-storage accounting and optional area projection.
//!
//! Resident bytes describe this build. Logical bytes use the documented
//! accounting unit. Area projections are estimates supplied with a caller's
//! reference area; they are not capacity or accuracy guarantees.

use auga_core::map::{Map, VOXELS_PER_BLOCK, VoxelBlock};

/// Logical bytes per voxel — documented layout's "@10 B" row: `sdf` (2) + `weight`
/// (2) + `m2` (2) + `rgb` (3) + `sources` (1).
pub const LOGICAL_VOXEL_BYTES: u64 = 10;

/// Measured storage and coverage statistics for one fused map.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MemoryReport {
    /// Blocks actually allocated.
    pub allocated_blocks: usize,
    /// Slab-pool capacity, blocks (the stated worst case, pre-allocated).
    pub capacity_blocks: usize,
    /// Logical map bytes: allocated blocks × 512 voxels × 10 B — the
    /// documented layout accounting unit.
    pub logical_map_bytes: u64,
    /// Resident bytes of the allocated blocks' voxel storage in this
    /// build: allocated blocks × `size_of::<VoxelBlock>()`.
    pub resident_block_bytes: u64,
    /// Resident bytes the pre-sized pool holds regardless of occupancy:
    /// capacity × `size_of::<VoxelBlock>()`.
    pub pool_capacity_bytes: u64,
    /// Horizontal area actually covered by `Observed` DEM cells, m²
    /// (`observed_cells × voxel_size²`) — the denominator of the density.
    pub covered_area_m2: f64,
    /// Voxel edge, metres.
    pub voxel_size_m: f64,
}

impl MemoryReport {
    /// Measures `map` and derives the covered area from the evaluation's
    /// `Observed` cell count.
    #[must_use]
    pub fn measure(map: &Map, observed_cells: usize) -> Self {
        let allocated_blocks = map.len();
        let capacity_blocks = map.block_capacity();
        let block_resident = core::mem::size_of::<VoxelBlock>() as u64;
        let voxel_size_m = f64::from(map.voxel_size());
        #[allow(clippy::cast_precision_loss)] // cell counts ≪ 2^52
        let covered_area_m2 = observed_cells as f64 * voxel_size_m * voxel_size_m;
        Self {
            allocated_blocks,
            capacity_blocks,
            logical_map_bytes: allocated_blocks as u64
                * VOXELS_PER_BLOCK as u64
                * LOGICAL_VOXEL_BYTES,
            resident_block_bytes: allocated_blocks as u64 * block_resident,
            pool_capacity_bytes: capacity_blocks as u64 * block_resident,
            covered_area_m2,
            voxel_size_m,
        }
    }

    /// Logical bytes per covered m²: every allocated block's logical bytes
    /// over the area of the evaluation's `Observed` cells. Both terms are
    /// measured, but over different footprints: blocks the integration
    /// allocated outside the evaluated region count in the numerator only,
    /// so the ratio overstates the density whenever integration reached
    /// beyond that region. `None` when nothing was covered (no density
    /// exists — never a division by zero).
    #[must_use]
    pub fn logical_bytes_per_m2(&self) -> Option<f64> {
        #[allow(clippy::cast_precision_loss)] // byte counts ≪ 2^52 here
        (self.covered_area_m2 > 0.0).then(|| self.logical_map_bytes as f64 / self.covered_area_m2)
    }

    /// Project logical bytes per square metre over a caller-supplied area.
    /// Returns `None` for invalid area, no coverage, or a non-finite result.
    #[must_use]
    pub fn projected_bytes_for_area(&self, area_m2: f64) -> Option<f64> {
        if !area_m2.is_finite() || area_m2 <= 0.0 {
            return None;
        }
        let projected = self.logical_bytes_per_m2()? * area_m2;
        projected.is_finite().then_some(projected)
    }
}

impl core::fmt::Display for MemoryReport {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        writeln!(
            f,
            "map memory (measured): {} blocks allocated of {} capacity; logical {:.3} MB \
             (10 B/voxel), resident voxel storage {:.3} MB, pre-sized pool {:.3} MB",
            self.allocated_blocks,
            self.capacity_blocks,
            to_mb(self.logical_map_bytes),
            to_mb(self.resident_block_bytes),
            to_mb(self.pool_capacity_bytes),
        )?;
        match self.logical_bytes_per_m2() {
            Some(density) => write!(
                f,
                "coverage {:.4} m² at {:.0} mm voxels; allocated bytes over covered area: {:.3} MB/m²",
                self.covered_area_m2,
                self.voxel_size_m * 1e3,
                density / 1e6,
            ),
            None => write!(f, "no covered area — no density is stated"),
        }
    }
}

#[allow(clippy::cast_precision_loss)] // byte counts ≪ 2^52 here
fn to_mb(bytes: u64) -> f64 {
    bytes as f64 / 1e6
}

#[cfg(test)]
mod tests {
    use super::*;
    use auga_core::Timestamp;
    use auga_core::map::{BlockId, MapParams};

    fn map_with_blocks(n: i32) -> Map {
        let mut map = Map::new(MapParams {
            voxel_size: 0.01,
            truncation_voxels: 4.0,
            block_capacity: 32,
            bounds: None,
        })
        .expect("valid params");
        for i in 0..n {
            map.allocate(BlockId::new(i, 0, 0), Timestamp::ORIGIN)
                .expect("capacity");
        }
        map
    }

    #[test]
    fn logical_bytes_follow_the_03_accounting() {
        let report = MemoryReport::measure(&map_with_blocks(3), 100);
        assert_eq!(report.allocated_blocks, 3);
        assert_eq!(report.logical_map_bytes, 3 * 512 * 10);
        // f32 voxel size rounds: compare with a relative tolerance.
        assert!((report.covered_area_m2 / 0.01 - 1.0).abs() < 1e-6);
        let density = report.logical_bytes_per_m2().expect("covered");
        assert!((density / (15_360.0 / 0.01) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn zero_coverage_states_no_density() {
        let report = MemoryReport::measure(&map_with_blocks(1), 0);
        assert_eq!(report.logical_bytes_per_m2(), None);
        assert_eq!(report.projected_bytes_for_area(1.0), None);
        assert!(report.to_string().contains("no density"));
    }

    #[test]
    fn projection_uses_the_caller_supplied_area() {
        // Two blocks contain 10,240 logical bytes. At 10 mm with 100
        // observed cells, the covered area is 0.01 m², so the 2 m² projection is
        // 2,048,000 B.
        let report = MemoryReport::measure(&map_with_blocks(2), 100);
        assert_eq!(report.projected_bytes_for_area(0.0), None);
        assert_eq!(report.projected_bytes_for_area(-1.0), None);
        assert_eq!(report.projected_bytes_for_area(f64::NAN), None);
        assert_eq!(report.projected_bytes_for_area(f64::MAX), None);
        let projected = report.projected_bytes_for_area(2.0).expect("covered");
        let hand_computed = 10_240.0 / (100.0 * 0.01 * 0.01) * 2.0;

        // Map voxel size is f32, so allow its small representation error.
        assert!(
            (projected / hand_computed - 1.0).abs() < 1e-6,
            "projected {projected}, expected {hand_computed}"
        );
    }

    #[test]
    fn display_reports_measured_bytes_and_area_density() {
        let report = MemoryReport::measure(&map_with_blocks(2), 50);
        let text = report.to_string();
        assert!(
            text.contains("allocated bytes over covered area"),
            "text: {text}"
        );
        assert!(text.contains("10 B/voxel"), "text: {text}");
        assert!(text.contains("MB/m²"), "text: {text}");
    }
}
