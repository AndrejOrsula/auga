//! Grouping a flagged-pixel mask into image-space bounding boxes.
//!
//! Deterministic by construction: the union–find pass visits pixels in raster
//! order, components are keyed by their smallest linear pixel index, and the
//! returned boxes are sorted by that key. No hash map reaches a number.

/// An inclusive image-space bounding box, in pixels.
///
/// `(min_u, min_v)` is the top-left pixel, `(max_u, max_v)` the bottom-right
/// pixel, both inside the box. `v` increases downward, matching the row-major
/// layout of [`ImageBuf`](auga_core::seam::ingest::ImageBuf).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageBox {
    /// Leftmost column, inclusive.
    pub min_u: u32,
    /// Topmost row, inclusive.
    pub min_v: u32,
    /// Rightmost column, inclusive.
    pub max_u: u32,
    /// Bottom row, inclusive.
    pub max_v: u32,
    /// How many flagged pixels the component contains (≤ the box area).
    pub pixels: u32,
}

/// Failure to group a mask because its pixel indices do not fit in `u32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub(super) enum RegionError {
    /// The image contains more pixels than the union-find index type supports.
    #[error("mask has {pixels} pixels; maximum is {max}", max = u32::MAX)]
    TooManyPixels { pixels: u64 },
    /// A required image-sized scratch buffer could not be reserved.
    #[error("mask scratch allocation failed")]
    AllocationFailed,
}

impl ImageBox {
    /// Area of the box in pixels (always ≥ [`Self::pixels`]).
    #[must_use]
    #[allow(clippy::cast_lossless)] // Widening casts are const here; `From` is not.
    pub const fn area(&self) -> u128 {
        (self.max_u as u128 - self.min_u as u128 + 1)
            * (self.max_v as u128 - self.min_v as u128 + 1)
    }
}

/// Disjoint-set forest over pixel indices; path halving, union by index so
/// the representative of a set is always its smallest member.
struct Forest {
    parent: Vec<u32>,
}

impl Forest {
    fn new(len: usize) -> Result<Self, RegionError> {
        let mut parent = Vec::new();
        parent
            .try_reserve_exact(len)
            .map_err(|_| RegionError::AllocationFailed)?;
        parent.extend((0..len).map(|i| u32::try_from(i).unwrap_or(u32::MAX)));
        Ok(Self { parent })
    }

    fn find(&mut self, mut i: u32) -> u32 {
        while let Some(&p) = self.parent.get(i as usize) {
            if p == i {
                return i;
            }
            // Path halving: point at the grandparent, then step up.
            let g = self.parent.get(p as usize).copied().unwrap_or(p);
            if let Some(slot) = self.parent.get_mut(i as usize) {
                *slot = g;
            }
            i = g;
        }
        i
    }

    fn union(&mut self, a: u32, b: u32) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra == rb {
            return;
        }
        // Smaller index wins, so a component's representative is its first
        // pixel in raster order — the stable key the output is sorted by.
        let (keep, drop) = if ra < rb { (ra, rb) } else { (rb, ra) };
        if let Some(slot) = self.parent.get_mut(drop as usize) {
            *slot = keep;
        }
    }
}

/// Groups `flagged` (row-major, `width · height` entries) into 8-connected
/// components, drops components smaller than `min_pixels`, and returns the
/// surviving components' bounding boxes ordered by their first pixel.
///
/// Returns [`RegionError::TooManyPixels`] when the image has more pixels than
/// can be represented by the union-find's `u32` indices.
pub(super) fn components(
    flagged: &[bool],
    width: u32,
    height: u32,
    min_pixels: u32,
) -> Result<Vec<ImageBox>, RegionError> {
    let (w, h) = (width as usize, height as usize);
    let pixel_count = u64::from(width) * u64::from(height);
    if pixel_count > u64::from(u32::MAX) {
        return Err(RegionError::TooManyPixels {
            pixels: pixel_count,
        });
    }
    if flagged.len() != w.saturating_mul(h) || w == 0 || h == 0 {
        return Ok(Vec::new());
    }
    let mut forest = Forest::new(flagged.len())?;
    for v in 0..h {
        for u in 0..w {
            let i = v * w + u;
            if flagged.get(i) != Some(&true) {
                continue;
            }
            // Only the four already-visited neighbours are needed for
            // 8-connectivity in a single raster pass.
            let link = |du: isize, dv: isize, forest: &mut Forest| {
                let (nu, nv) = (u as isize + du, v as isize + dv);
                if nu < 0 || nv < 0 || nu >= w as isize || nv >= h as isize {
                    return;
                }
                let j = nv as usize * w + nu as usize;
                if flagged.get(j) == Some(&true) {
                    forest.union(
                        u32::try_from(i).unwrap_or(u32::MAX),
                        u32::try_from(j).unwrap_or(u32::MAX),
                    );
                }
            };
            link(-1, 0, &mut forest);
            link(-1, -1, &mut forest);
            link(0, -1, &mut forest);
            link(1, -1, &mut forest);
        }
    }

    // Accumulate per-root extents in a dense array indexed by pixel, so no
    // hash map is involved and the traversal order is the raster order.
    let mut boxes: Vec<Option<ImageBox>> = Vec::new();
    boxes
        .try_reserve_exact(flagged.len())
        .map_err(|_| RegionError::AllocationFailed)?;
    boxes.resize(flagged.len(), None);
    for v in 0..h {
        for u in 0..w {
            let i = v * w + u;
            if flagged.get(i) != Some(&true) {
                continue;
            }
            let root = forest.find(u32::try_from(i).unwrap_or(u32::MAX)) as usize;
            let (uu, vv) = (u32::try_from(u).unwrap_or(0), u32::try_from(v).unwrap_or(0));
            match boxes.get_mut(root) {
                Some(Some(b)) => {
                    b.min_u = b.min_u.min(uu);
                    b.min_v = b.min_v.min(vv);
                    b.max_u = b.max_u.max(uu);
                    b.max_v = b.max_v.max(vv);
                    b.pixels += 1;
                }
                Some(slot @ None) => {
                    *slot = Some(ImageBox {
                        min_u: uu,
                        min_v: vv,
                        max_u: uu,
                        max_v: vv,
                        pixels: 1,
                    });
                }
                None => {}
            }
        }
    }

    let mut result = Vec::new();
    result
        .try_reserve_exact(flagged.len())
        .map_err(|_| RegionError::AllocationFailed)?;
    result.extend(
        boxes
            .into_iter()
            .flatten()
            .filter(|b| b.pixels >= min_pixels),
    );
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mask(w: usize, h: usize, on: &[(usize, usize)]) -> Vec<bool> {
        let mut m = vec![false; w * h];
        for &(u, v) in on {
            if let Some(slot) = m.get_mut(v * w + u) {
                *slot = true;
            }
        }
        m
    }

    #[test]
    fn empty_mask_has_no_components() {
        assert!(components(&mask(8, 8, &[]), 8, 8, 1).unwrap().is_empty());
    }

    #[test]
    fn one_square_is_one_box() {
        let on: Vec<(usize, usize)> = (2..5).flat_map(|u| (3..6).map(move |v| (u, v))).collect();
        let got = components(&mask(10, 10, &on), 10, 10, 1).unwrap();
        assert_eq!(got.len(), 1);
        let b = got[0];
        assert_eq!(
            (b.min_u, b.min_v, b.max_u, b.max_v, b.pixels),
            (2, 3, 4, 5, 9)
        );
        assert_eq!(b.area(), 9);
    }

    #[test]
    fn area_widens_before_multiplying() {
        let b = ImageBox {
            min_u: 0,
            min_v: 0,
            max_u: 65_535,
            max_v: 65_535,
            pixels: 1,
        };
        assert_eq!(b.area(), 1_u128 << 32);
    }

    /// Diagonal touching counts as connected (8-connectivity), so the two
    /// squares below are ONE component — a 4-connected implementation would
    /// return two and fail here.
    #[test]
    fn diagonal_contact_is_one_component() {
        let got = components(&mask(6, 6, &[(1, 1), (2, 2)]), 6, 6, 1).unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].pixels, 2);
    }

    #[test]
    fn separated_blobs_stay_separate_and_sort_by_first_pixel() {
        let got = components(&mask(9, 4, &[(0, 0), (1, 0), (7, 3), (8, 3)]), 9, 4, 1).unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].min_u, 0);
        assert_eq!(got[1].min_u, 7);
    }

    /// Pins the documented union–find invariant: a component's representative
    /// is its **smallest** member, so the output order is by first pixel in
    /// raster order and not by anything else.
    ///
    /// The shape is chosen so the two rules disagree. Component A is a
    /// vertical bar at `u = 0` spanning indices 0, 10, 20, 30; component B is
    /// two pixels at indices 12, 13. Keeping the smaller root puts A first
    /// (0 < 12); keeping the *larger* root would put B first (13 < 30) — the
    /// boxes are accumulated in a dense array indexed by root, so the
    /// tie-break, not the geometry, decides the order.
    #[test]
    fn component_representative_is_its_smallest_pixel() {
        let on = [(0, 0), (0, 1), (0, 2), (0, 3), (2, 1), (3, 1)];
        let got = components(&mask(10, 4, &on), 10, 4, 2).unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(
            (got[0].min_u, got[0].pixels),
            (0, 4),
            "the component whose first pixel is index 0 must be reported first"
        );
        assert_eq!((got[1].min_u, got[1].pixels), (2, 2));
    }

    /// Two arms that only meet at a later pixel keep the **smaller** root.
    ///
    /// On a 10 × 4 mask, a V: left arm (0,0) (1,1) (2,2), right arm (6,0)
    /// (5,1) (4,2), joined diagonally by (3,3); plus a lone pixel (3,0)
    /// touching neither. In raster order the arms are separate components
    /// with roots 0 and 6 until pixel (3,3) links first to (2,2) — root 0 —
    /// and then to (4,2) — root 6. Merging there must keep root 0, so the V
    /// (first pixel index 0) is reported before the lone pixel (index 3).
    /// Keeping the second root would key the V at 6 and report it second.
    #[test]
    fn arms_merging_at_a_later_pixel_keep_the_smaller_root() {
        let on = [
            (0, 0),
            (1, 1),
            (2, 2),
            (6, 0),
            (5, 1),
            (4, 2),
            (3, 3),
            (3, 0),
        ];
        let got = components(&mask(10, 4, &on), 10, 4, 1).unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(
            (
                got[0].min_u,
                got[0].min_v,
                got[0].max_u,
                got[0].max_v,
                got[0].pixels
            ),
            (0, 0, 6, 3, 7),
            "the V (first pixel index 0) must come first: {got:?}"
        );
        assert_eq!(
            (
                got[1].min_u,
                got[1].min_v,
                got[1].max_u,
                got[1].max_v,
                got[1].pixels
            ),
            (3, 0, 3, 0, 1)
        );
    }

    /// The up-right neighbour of a right-edge pixel is outside the image;
    /// it must not wrap to the first pixel of the pixel's own row. On a
    /// 4 × 2 mask, (3,1) and (0,1) are three columns apart and stay two
    /// components.
    #[test]
    fn a_right_edge_pixel_does_not_wrap_to_the_row_start() {
        let got = components(&mask(4, 2, &[(0, 1), (3, 1)]), 4, 2, 1).unwrap();
        assert_eq!(got.len(), 2, "{got:?}");
        assert_eq!((got[0].min_u, got[0].pixels), (0, 1));
        assert_eq!((got[1].min_u, got[1].pixels), (3, 1));
    }

    /// Exactly `u32::MAX` pixels still fit the `u32` index type:
    /// 65,537 × 65,535 = 65,536² − 1 = 4,294,967,295. Only the pixel count
    /// is under test, so an empty (wrong-length) mask is passed and the
    /// answer is the ordinary "nothing" rather than `TooManyPixels`.
    #[test]
    fn exactly_u32_max_pixels_is_within_the_index_range() {
        assert_eq!(65_537_u64 * 65_535, u64::from(u32::MAX));
        assert_eq!(components(&[], 65_537, 65_535, 1), Ok(Vec::new()));
    }

    #[test]
    fn speckle_below_min_pixels_is_dropped() {
        let got = components(&mask(9, 4, &[(0, 0), (1, 0), (7, 3)]), 9, 4, 2).unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].pixels, 2);
    }

    #[test]
    fn wrong_length_mask_yields_nothing() {
        assert!(components(&[true, false], 8, 8, 1).unwrap().is_empty());
    }

    #[test]
    fn mask_over_u32_pixel_limit_returns_typed_error() {
        let result = components(&[], 65_536, 65_536, 1);
        assert_eq!(
            result,
            Err(RegionError::TooManyPixels {
                pixels: 1_u64 << 32,
            })
        );
    }

    #[test]
    fn oversized_scratch_reservation_returns_typed_error() {
        assert!(matches!(
            Forest::new(usize::MAX),
            Err(RegionError::AllocationFailed)
        ));
    }

    /// The derived error text retains the explicit maximum,
    /// written out by hand (`u32::MAX` = 4,294,967,295), and neither
    /// variant has a source.
    #[test]
    fn region_error_display_is_unchanged() {
        use std::error::Error as _;

        let table = [
            (
                RegionError::TooManyPixels {
                    pixels: 4_294_967_296,
                },
                "mask has 4294967296 pixels; maximum is 4294967295",
            ),
            (
                RegionError::AllocationFailed,
                "mask scratch allocation failed",
            ),
        ];
        for (error, display) in table {
            assert_eq!(error.to_string(), display, "Display of {error:?}");
            assert!(error.source().is_none(), "source() of {error:?}");
        }
    }
}
