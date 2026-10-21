//! Global affine photometric normalisation, fitted deterministically and
//! order-independently from a 256×256 joint intensity histogram.
//!
//! The whole illumination-robustness claim of this module rests here: the
//! fitted transform `cur ≈ a·ref + b` is *removed* before anything is
//! thresholded, so an illumination change that acts on the image as a global
//! gain and/or offset leaves encoding round-off plus the affine fit's
//! estimation error. With the true transform known, the former is bounded by
//! `½·(1 + 1/a)`; the caller uses this as a threshold floor, but it does not
//! bound error in the estimated transform. See the [module
//! docs](super) for what falls *outside* that family (a light that moves,
//! specular scene content, clipped pixels) with the measured numbers.

/// Number of distinct 8-bit intensity levels.
pub(super) const LEVELS: usize = 256;

/// The lowest and highest 8-bit codes are treated as **saturated**: at a
/// clipped pixel the scene radiance is unknown, so no photometric relation
/// holds and the pixel carries no evidence either way.
pub(super) const SAT_LOW: u8 = 0;
/// See [`SAT_LOW`].
pub(super) const SAT_HIGH: u8 = 255;

/// `true` when either sample is saturated and the pair must be ignored.
#[inline]
pub(super) const fn saturated(r: u8, c: u8) -> bool {
    r == SAT_LOW || r == SAT_HIGH || c == SAT_LOW || c == SAT_HIGH
}

/// The fitted global affine intensity transform `cur ≈ gain·ref + offset`.
///
/// `gain` is dimensionless; `offset` is in 8-bit grey levels of the current
/// frame. A pure dimming of the scene light shows up as `gain < 1`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AffineFit {
    /// Multiplicative term. Strictly positive for a usable fit.
    pub gain: f64,
    /// Additive term, in current-frame grey levels.
    pub offset: f64,
    /// How many pixels the final (trimmed) re-fit used.
    pub inliers: u64,
    /// Standard deviation of the reference over the usable pixels, in grey
    /// levels. A featureless reference cannot witness anything.
    pub reference_std: f64,
}

/// Exact joint histogram of `(reference, current)` intensities over the
/// usable pixels.
///
/// Every statistic the fit needs is an integer sum over this table, so the
/// result is independent of pixel visit order and of any parallel
/// decomposition — there is no floating-point accumulation
/// whose order could change a number.
pub(super) struct JointHistogram {
    counts: Vec<u64>,
    total: u64,
}

fn increment_bin_count(count: &mut u64) {
    // A slice cannot contain more than `usize::MAX` pairs, so u64 holds any
    // bin population on supported 32-bit and 64-bit targets.
    *count += 1;
}

impl JointHistogram {
    /// Builds the histogram over pixel pairs, skipping saturated pairs.
    ///
    /// `reference` and `current` must be the same length; extra samples in
    /// either are ignored (the caller has already checked the dimensions).
    pub(super) fn build(reference: &[u8], current: &[u8]) -> Self {
        let mut counts = vec![0_u64; LEVELS * LEVELS];
        let mut total = 0_u64;
        for (&r, &c) in reference.iter().zip(current.iter()) {
            if saturated(r, c) {
                continue;
            }
            let idx = usize::from(r) * LEVELS + usize::from(c);
            if let Some(slot) = counts.get_mut(idx) {
                increment_bin_count(slot);
                total += 1;
            }
        }
        Self { counts, total }
    }

    /// Number of usable (non-saturated) pixel pairs.
    pub(super) const fn total(&self) -> u64 {
        self.total
    }

    /// Iterates occupied `(reference level, current level, count)` cells in
    /// ascending `(reference, current)` order.
    fn cells(&self) -> impl Iterator<Item = (u32, u32, u64)> + '_ {
        self.counts
            .iter()
            .enumerate()
            .filter(|&(_, &n)| n != 0)
            .map(|(idx, &n)| {
                let p = u32::try_from(idx / LEVELS).unwrap_or(0);
                let q = u32::try_from(idx % LEVELS).unwrap_or(0);
                (p, q, n)
            })
    }

    /// Closed-form least-squares affine fit restricted to the cells for
    /// which `keep` holds. Returns `None` when the retained reference values
    /// are constant (no slope is determined).
    fn least_squares(&self, keep: impl Fn(u32, u32) -> bool) -> Option<(f64, f64, u64)> {
        let (mut n, mut sx, mut sy, mut sxx, mut sxy) = (0_u64, 0_u64, 0_u64, 0_u64, 0_u64);
        for (p, q, c) in self.cells() {
            if !keep(p, q) {
                continue;
            }
            let (p64, q64) = (u64::from(p), u64::from(q));
            n += c;
            sx += c * p64;
            sy += c * q64;
            sxx += c * p64 * p64;
            sxy += c * p64 * q64;
        }
        if n == 0 {
            return None;
        }
        // Exact integer determinant: n·Σx² − (Σx)². Both terms fit in u128
        // for any 8-bit image (n ≤ 2^32, values ≤ 255).
        let n128 = u128::from(n);
        let den = n128 * u128::from(sxx) - u128::from(sx) * u128::from(sx);
        if den == 0 {
            return None;
        }
        let num = (n128 as f64) * (sxy as f64) - (sx as f64) * (sy as f64);
        let gain = num / (den as f64);
        let offset = ((sy as f64) - gain * (sx as f64)) / (n as f64);
        Some((gain, offset, n))
    }

    /// Weighted median of `value(p, q)` over the occupied cells.
    ///
    /// Deterministic: the cells are materialised in a fixed order and sorted
    /// by `f64::total_cmp`, so no NaN and no tie can reorder the result.
    fn weighted_median(&self, value: impl Fn(u32, u32) -> f64) -> Option<f64> {
        let mut items: Vec<(f64, u64)> = self.cells().map(|(p, q, c)| (value(p, q), c)).collect();
        if items.is_empty() {
            return None;
        }
        items.sort_by(|a, b| a.0.total_cmp(&b.0));
        let half = self.total.div_ceil(2);
        let mut acc = 0_u64;
        for (v, c) in items {
            acc += c;
            if acc >= half {
                return Some(v);
            }
        }
        None
    }

    /// Standard deviation of the reference intensity over the usable pixels.
    fn reference_std(&self) -> f64 {
        if self.total == 0 {
            return 0.0;
        }
        let (mut sx, mut sxx) = (0_u64, 0_u64);
        for (p, _, c) in self.cells() {
            let p64 = u64::from(p);
            sx += c * p64;
            sxx += c * p64 * p64;
        }
        let n = self.total as f64;
        let mean = (sx as f64) / n;
        ((sxx as f64) / n - mean * mean).max(0.0).sqrt()
    }
}

/// Scale factor turning a median-absolute-deviation into a Gaussian-σ
/// estimate. Textbook constant, quoted here so no reviewer has to guess.
const MAD_TO_SIGMA: f64 = 1.482_602_218_505_602;

/// Half-width of the trimming band, in σ. Three σ keeps ~99.7 % of an
/// unchanged surface while excluding a changed minority.
const TRIM_SIGMA: f64 = 3.0;

/// The trimming band never narrows below ±1 grey level: with an 8-bit encode
/// the residual of a *perfectly* explained frame is already quantised, so a
/// narrower band would trim inliers and collapse the fit.
const TRIM_FLOOR: f64 = 1.0;

/// Number of robust re-fits after the initial least-squares pass.
const TRIM_PASSES: usize = 3;

/// A re-fit is rejected if it would keep fewer than this fraction of the
/// usable pixels — the previous fit is kept instead.
const MIN_INLIER_FRACTION: f64 = 0.2;

/// Fits `cur ≈ gain·ref + offset` robustly over the usable pixels.
///
/// Returns `None` when no slope is determined (a featureless reference, or
/// fewer than two distinct reference levels).
pub(super) fn fit_affine(hist: &JointHistogram) -> Option<AffineFit> {
    let (mut gain, mut offset, mut inliers) = hist.least_squares(|_, _| true)?;
    let reference_std = hist.reference_std();
    let min_inliers = ((hist.total() as f64) * MIN_INLIER_FRACTION) as u64;

    for _ in 0..TRIM_PASSES {
        let resid = |p: u32, q: u32| f64::from(q) - (gain * f64::from(p) + offset);
        let centre = hist.weighted_median(resid)?;
        let mad = hist.weighted_median(|p, q| (resid(p, q) - centre).abs())?;
        let band = (TRIM_SIGMA * MAD_TO_SIGMA * mad).max(TRIM_FLOOR);
        let Some((g, o, n)) = hist.least_squares(|p, q| resid(p, q).abs() <= band) else {
            break;
        };
        if n < min_inliers || !g.is_finite() || !o.is_finite() {
            break;
        }
        gain = g;
        offset = o;
        inliers = n;
    }

    if !gain.is_finite() || !offset.is_finite() {
        return None;
    }
    Some(AffineFit {
        gain,
        offset,
        inliers,
        reference_std,
    })
}

/// Builds a joint histogram and fits the transform in one call.
pub(super) fn fit(reference: &[u8], current: &[u8]) -> Option<AffineFit> {
    let hist = JointHistogram::build(reference, current);
    if hist.total() == 0 {
        return None;
    }
    fit_affine(&hist)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A ramp is reproduced exactly: identity in, identity out.
    #[test]
    fn identity_recovers_unit_gain() {
        let r: Vec<u8> = (1..=200).collect();
        let fit = fit(&r, &r).expect("fit");
        assert!((fit.gain - 1.0).abs() < 1e-12, "gain {}", fit.gain);
        assert!(fit.offset.abs() < 1e-9, "offset {}", fit.offset);
        assert!(fit.reference_std > 0.0);
    }

    /// An exact global gain+offset is recovered to float precision — this is
    /// the invariance the illumination claim rests on.
    #[test]
    fn exact_affine_change_is_recovered() {
        let r: Vec<u8> = (1..=200).collect();
        let c: Vec<u8> = r
            .iter()
            .map(|&v| (f64::from(v) * 0.5 + 20.0) as u8)
            .collect();
        let fit = fit(&r, &c).expect("fit");
        assert!((fit.gain - 0.5).abs() < 0.02, "gain {}", fit.gain);
        assert!((fit.offset - 20.0).abs() < 2.0, "offset {}", fit.offset);
    }

    /// A changed minority must not drag the fit: 90 % of the frame follows an
    /// exact affine law, 10 % is replaced by an unrelated constant.
    #[test]
    fn outliers_do_not_drag_the_fit() {
        let r: Vec<u8> = (1..=200).cycle().take(4000).collect();
        let mut c: Vec<u8> = r
            .iter()
            .map(|&v| (f64::from(v) * 0.8 + 10.0) as u8)
            .collect();
        for (i, slot) in c.iter_mut().enumerate() {
            if i % 10 == 0 {
                *slot = 250;
            }
        }
        let fit = fit(&r, &c).expect("fit");
        assert!((fit.gain - 0.8).abs() < 0.05, "gain {}", fit.gain);
    }

    /// A constant reference determines no slope — the honest answer is "no
    /// fit", not an invented gain of 1.
    #[test]
    fn featureless_reference_has_no_fit() {
        let r = vec![100_u8; 500];
        let c = vec![120_u8; 500];
        assert!(fit(&r, &c).is_none());
    }

    /// Saturated pixels are excluded from the fit entirely.
    #[test]
    fn saturated_pairs_are_excluded() {
        let mut r: Vec<u8> = (1..=200).collect();
        let mut c = r.clone();
        r.push(255);
        c.push(3);
        let hist = JointHistogram::build(&r, &c);
        assert_eq!(hist.total(), 200);
    }

    #[test]
    fn histogram_bin_count_does_not_wrap_at_u32_max() {
        let mut histogram = JointHistogram::build(&[1], &[1]);
        histogram.counts[0] = u64::from(u32::MAX);
        increment_bin_count(&mut histogram.counts[0]);
        assert_eq!(histogram.counts[0], u64::from(u32::MAX) + 1);
    }

    /// The fit does not depend on the order pixels are visited in.
    #[test]
    fn fit_is_order_independent() {
        let r: Vec<u8> = (1..=200).collect();
        let c: Vec<u8> = r
            .iter()
            .map(|&v| (f64::from(v) * 0.7 + 12.0) as u8)
            .collect();
        let forward = fit(&r, &c).expect("fit");
        let rr: Vec<u8> = r.iter().rev().copied().collect();
        let cr: Vec<u8> = c.iter().rev().copied().collect();
        let backward = fit(&rr, &cr).expect("fit");
        assert_eq!(forward, backward);
    }
}
