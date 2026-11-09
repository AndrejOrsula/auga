//! Minimal honest support types for the seam currencies.
//!
//! Everything here validates its invariant at construction and offers **no
//! optimistic default**: there is no implicit/default zero covariance, no
//! all-valid mask and no `Default` that would fabricate certainty.
//! Explicit covariance matrices may contain zero entries, as validation
//! requires only a non-negative diagonal.

/// A value that failed a support-type invariant at construction.
///
/// Support types never store an invalid value, so this is returned by the
/// validating constructors instead of ever panicking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum InvalidValue {
    /// The input contained a NaN or infinite component.
    #[error("value is not finite")]
    NonFinite,
    /// The input was zero or negative where strict positivity is required.
    #[error("value is not strictly positive")]
    NonPositive,
    /// The input lies outside the closed unit interval `[0, 1]`.
    #[error("value is outside [0, 1]")]
    OutOfUnitRange,
    /// A matrix that must be symmetric is not (beyond tolerance).
    #[error("matrix is not symmetric")]
    NotSymmetric,
    /// A covariance diagonal entry is negative.
    #[error("covariance diagonal entry is negative")]
    NegativeDiagonal,
    /// Two buffers that must agree in length do not.
    #[error("length mismatch: expected {expected}, found {found}")]
    LengthMismatch {
        /// The length the invariant requires.
        expected: usize,
        /// The length actually supplied.
        found: usize,
    },
    /// A dimension that must be non-zero is zero.
    #[error("dimension is zero")]
    ZeroDimension,
    /// Allocation for an input-sized support buffer failed.
    #[error("allocation failed")]
    AllocationFailed,
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// The floating-point scalars [`PositiveFinite`] accepts: `f32` and `f64`.
///
/// Sealed — the set of scalar kinds is closed by design.
pub trait FloatScalar:
    sealed::Sealed + Copy + PartialEq + PartialOrd + core::fmt::Debug + core::fmt::Display + 'static
{
    /// Whether the value is finite (neither NaN nor infinite).
    fn is_finite_scalar(self) -> bool;
    /// Whether the value is strictly greater than zero.
    fn is_strictly_positive(self) -> bool;
}

impl FloatScalar for f32 {
    fn is_finite_scalar(self) -> bool {
        self.is_finite()
    }
    fn is_strictly_positive(self) -> bool {
        self > 0.0
    }
}

impl FloatScalar for f64 {
    fn is_finite_scalar(self) -> bool {
        self.is_finite()
    }
    fn is_strictly_positive(self) -> bool {
        self > 0.0
    }
}

/// A finite, strictly positive scalar — the type of every standard
/// deviation in the geometry currency.
///
/// Zero is rejected on purpose: a σ of exactly zero claims perfect
/// certainty, which no measurement has; a provider that cannot estimate σ
/// declares a conservative prior instead. There is deliberately no
/// `Default`.
///
/// ```
/// use auga_core::PositiveFinite;
/// assert!(PositiveFinite::new(0.003_f64).is_ok());
/// assert!(PositiveFinite::new(0.0_f64).is_err());
/// assert!(PositiveFinite::new(-1.0_f32).is_err());
/// assert!(PositiveFinite::new(f64::NAN).is_err());
/// assert!(PositiveFinite::new(f32::INFINITY).is_err());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct PositiveFinite<T: FloatScalar>(T);

impl<T: FloatScalar> PositiveFinite<T> {
    /// Validates and wraps a scalar.
    ///
    /// # Errors
    ///
    /// [`InvalidValue::NonFinite`] for NaN/±∞, [`InvalidValue::NonPositive`]
    /// for zero or negative input.
    pub fn new(value: T) -> Result<Self, InvalidValue> {
        if !value.is_finite_scalar() {
            return Err(InvalidValue::NonFinite);
        }
        if !value.is_strictly_positive() {
            return Err(InvalidValue::NonPositive);
        }
        Ok(Self(value))
    }

    /// The wrapped scalar. Guaranteed finite and `> 0`.
    #[must_use]
    pub fn get(self) -> T {
        self.0
    }
}

/// A probability in the closed unit interval `[0, 1]`, finite by
/// construction.
///
/// The endpoints are allowed — "certainly free" and "certainly not" are
/// legitimate statements — but they must be *stated*, never defaulted:
/// there is no `Default`.
///
/// ```
/// use auga_core::Probability;
/// assert!(Probability::new(0.0).is_ok());
/// assert!(Probability::new(1.0).is_ok());
/// assert!(Probability::new(1.5).is_err());
/// assert!(Probability::new(-0.1).is_err());
/// assert!(Probability::new(f64::NAN).is_err());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Probability(f64);

impl Probability {
    /// Validates and wraps a probability.
    ///
    /// # Errors
    ///
    /// [`InvalidValue::NonFinite`] for NaN/±∞,
    /// [`InvalidValue::OutOfUnitRange`] outside `[0, 1]`.
    pub fn new(value: f64) -> Result<Self, InvalidValue> {
        if !value.is_finite() {
            return Err(InvalidValue::NonFinite);
        }
        if !(0.0..=1.0).contains(&value) {
            return Err(InvalidValue::OutOfUnitRange);
        }
        Ok(Self(value))
    }

    /// The wrapped value. Guaranteed finite and in `[0, 1]`.
    #[must_use]
    pub fn get(self) -> f64 {
        self.0
    }
}

/// An owned, contiguous buffer of evidence samples.
///
/// A newtype over `Vec<T>` that provides a consistent buffer type for APIs.
#[derive(Debug, Clone, PartialEq)]
pub struct Buf<T>(Vec<T>);

impl<T> Buf<T> {
    /// Wraps an owned vector of samples.
    #[must_use]
    pub fn from_vec(samples: Vec<T>) -> Self {
        Self(samples)
    }

    /// The samples as a slice.
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.0
    }

    /// Number of samples.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether the buffer holds no samples.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Consumes the buffer, returning the owned samples.
    #[must_use]
    pub fn into_vec(self) -> Vec<T> {
        self.0
    }
}

/// Per-sample validity for an evidence buffer.
///
/// Records which pixels/points the provider itself rejects (sky,
/// saturation, shadow, dynamic mask). **Never silently zero-filled** and
/// never defaulted: there is no `Default` and no all-valid convenience —
/// a provider states validity explicitly, sample by sample.
///
/// ```
/// use auga_core::ValidityMask;
/// let m = ValidityMask::from_bools(&[true, false, true]);
/// assert_eq!(m.len(), 3);
/// assert_eq!(m.get(1), Some(false));
/// assert_eq!(m.get(3), None); // out of range is absence, not a panic
/// assert_eq!(m.count_valid(), 2);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidityMask {
    bits: Vec<u64>,
    len: usize,
}

impl ValidityMask {
    /// Builds a mask from explicit per-sample flags.
    ///
    /// **Allocation bound:** the mask stores `flags.len().div_ceil(64)`
    /// words: at most one eighth of the bytes of the `flags` slice the
    /// caller already holds, plus one 8-byte word. A caller sizing a mask
    /// from an untrusted count rather than from a held slice uses the
    /// fallible [`try_from_fn`](Self::try_from_fn) instead.
    #[must_use]
    pub fn from_bools(flags: &[bool]) -> Self {
        let mut bits = vec![0_u64; flags.len().div_ceil(64)];
        for (i, &valid) in flags.iter().enumerate() {
            if valid && let Some(word) = bits.get_mut(i / 64) {
                *word |= 1 << (i % 64);
            }
        }
        Self {
            bits,
            len: flags.len(),
        }
    }

    /// Builds a mask by evaluating one validity flag per sample index.
    ///
    /// Storage is reserved fallibly before evaluating `is_valid`, so an
    /// allocation failure returns an error without partially invoking the
    /// callback. Bits use the same layout as [`from_bools`](Self::from_bools).
    ///
    /// ```
    /// use auga_core::ValidityMask;
    /// let mask = ValidityMask::try_from_fn(4, |index| index % 2 == 0)
    ///     .expect("small mask allocation");
    /// assert_eq!(mask.get(0), Some(true));
    /// assert_eq!(mask.get(1), Some(false));
    /// assert_eq!(mask.count_valid(), 2);
    /// ```
    ///
    /// # Errors
    ///
    /// [`InvalidValue::AllocationFailed`] if the mask storage cannot be
    /// reserved.
    pub fn try_from_fn(
        len: usize,
        mut is_valid: impl FnMut(usize) -> bool,
    ) -> Result<Self, InvalidValue> {
        let word_count = len.div_ceil(64);
        let mut bits = Vec::new();
        bits.try_reserve_exact(word_count)
            .map_err(|_| InvalidValue::AllocationFailed)?;
        bits.resize(word_count, 0_u64);
        for index in 0..len {
            if is_valid(index)
                && let Some(word) = bits.get_mut(index / 64)
            {
                *word |= 1 << (index % 64);
            }
        }
        Ok(Self { bits, len })
    }

    /// The validity of sample `index`, or `None` if out of range.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<bool> {
        if index >= self.len {
            return None;
        }
        Some(self.bits[index / 64] & (1 << (index % 64)) != 0)
    }

    /// Number of samples covered by the mask.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the mask covers no samples.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of samples marked valid.
    #[must_use]
    pub fn count_valid(&self) -> usize {
        self.bits.iter().map(|w| w.count_ones() as usize).sum()
    }
}

/// Validates a row-major square matrix: finite, symmetric (within a small
/// relative tolerance) and with a non-negative diagonal.
fn validate_covariance(rows: &[f64], dim: usize) -> Result<(), InvalidValue> {
    debug_assert_eq!(rows.len(), dim * dim);
    if rows.iter().any(|v| !v.is_finite()) {
        return Err(InvalidValue::NonFinite);
    }
    let max_abs = rows.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
    let tol = 1e-9 * max_abs;
    for r in 0..dim {
        if rows[r * dim + r] < 0.0 {
            return Err(InvalidValue::NegativeDiagonal);
        }
        for c in (r + 1)..dim {
            if (rows[r * dim + c] - rows[c * dim + r]).abs() > tol {
                return Err(InvalidValue::NotSymmetric);
            }
        }
    }
    Ok(())
}

macro_rules! covariance_impl {
    ($name:ident, $dim:expr, $len:expr) => {
        impl $name {
            /// Validates and wraps a row-major matrix.
            ///
            /// There is no implicit
            /// or `Default` zero construction. Explicitly supplied zero
            /// matrices pass this non-negative-diagonal validation and
            /// claim perfect certainty.
            ///
            /// Symmetry and a non-negative diagonal are necessary, but not
            /// sufficient, for positive semidefiniteness; this constructor does
            /// not perform a full PSD check.
            ///
            /// # Errors
            ///
            /// [`InvalidValue::NonFinite`], [`InvalidValue::NotSymmetric`]
            /// or [`InvalidValue::NegativeDiagonal`].
            pub fn from_row_major(rows: [f64; $len]) -> Result<Self, InvalidValue> {
                validate_covariance(&rows, $dim)?;
                Ok(Self(rows))
            }

            /// The matrix in row-major order.
            #[must_use]
            pub fn as_row_major(&self) -> &[f64; $len] {
                &self.0
            }

            /// The diagonal (the per-axis variances).
            #[must_use]
            pub fn diagonal(&self) -> [f64; $dim] {
                core::array::from_fn(|i| self.0[i * $dim + i])
            }
        }
    };
}

/// A 3×3 covariance over a position, row-major, in m².
///
/// Symmetric with a non-negative diagonal by construction; no `Default`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Covariance3([f64; 9]);
covariance_impl!(Covariance3, 3, 9);

/// A 6×6 covariance over an SE(3) perturbation — translation in m²,
/// rotation in rad², row-major with translation first.
///
/// Symmetric with a non-negative diagonal by construction; no `Default`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Covariance6([f64; 36]);
covariance_impl!(Covariance6, 6, 36);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positive_finite_rejects_dishonest_input() {
        assert_eq!(PositiveFinite::new(0.0_f64), Err(InvalidValue::NonPositive));
        assert_eq!(PositiveFinite::new(0.0_f32), Err(InvalidValue::NonPositive));
        assert_eq!(
            PositiveFinite::new(-3.0_f32),
            Err(InvalidValue::NonPositive)
        );
        assert_eq!(PositiveFinite::new(f64::NAN), Err(InvalidValue::NonFinite));
        assert_eq!(
            PositiveFinite::new(f32::NEG_INFINITY),
            Err(InvalidValue::NonFinite)
        );
        // Reason: value verified finite-positive on the line above's dual.
        assert_eq!(PositiveFinite::new(2.5_f64).unwrap().get(), 2.5);
    }

    #[test]
    fn probability_accepts_endpoints_and_rejects_outside() {
        assert!(Probability::new(0.0).is_ok());
        assert!(Probability::new(1.0).is_ok());
        assert_eq!(
            Probability::new(1.0 + 1e-9),
            Err(InvalidValue::OutOfUnitRange)
        );
        assert_eq!(
            Probability::new(-f64::MIN_POSITIVE),
            Err(InvalidValue::OutOfUnitRange)
        );
        assert_eq!(
            Probability::new(f64::INFINITY),
            Err(InvalidValue::NonFinite)
        );
        assert_eq!(Probability::new(0.25).unwrap().get(), 0.25);
    }

    #[test]
    fn buffer_accessors_preserve_owned_samples() {
        let samples = Buf::from_vec(vec![2, 5, 8]);
        assert_eq!(samples.as_slice(), &[2, 5, 8]);
        assert_eq!(samples.len(), 3);
        assert!(!samples.is_empty());
        assert_eq!(samples.into_vec(), vec![2, 5, 8]);

        let empty = Buf::<u8>::from_vec(Vec::new());
        assert!(empty.is_empty());
        assert_eq!(empty.as_slice(), &[]);
        assert_eq!(empty.len(), 0);
    }

    #[test]
    fn validity_mask_round_trips_across_word_boundaries() {
        let flags: Vec<bool> = (0..130).map(|i| i % 3 == 0).collect();
        let mask = ValidityMask::from_bools(&flags);
        assert_eq!(mask.len(), 130);
        for (i, &f) in flags.iter().enumerate() {
            assert_eq!(mask.get(i), Some(f), "sample {i}");
        }
        assert_eq!(mask.get(130), None);
        assert_eq!(mask.count_valid(), flags.iter().filter(|&&f| f).count());
        assert!(ValidityMask::from_bools(&[]).is_empty());
        assert!(!mask.is_empty());
    }

    #[test]
    fn covariance_rejects_asymmetry_nonfinite_and_negative_diagonal() {
        let mut m = [0.0; 9];
        m[0] = 1.0;
        m[4] = 1.0;
        m[8] = 1.0;
        assert!(Covariance3::from_row_major(m).is_ok());

        let mut asym = m;
        asym[1] = 0.5; // m[3] stays 0.0
        assert_eq!(
            Covariance3::from_row_major(asym),
            Err(InvalidValue::NotSymmetric)
        );

        let mut neg = m;
        neg[4] = -1.0;
        assert_eq!(
            Covariance3::from_row_major(neg),
            Err(InvalidValue::NegativeDiagonal)
        );

        let mut nan = m;
        nan[2] = f64::NAN;
        assert_eq!(
            Covariance3::from_row_major(nan),
            Err(InvalidValue::NonFinite)
        );

        let big = [0.0; 36];
        // All-zero is symmetric with a non-negative diagonal: constructible,
        // but only ever *explicitly* — there is no Default to reach it.
        assert!(Covariance6::from_row_major(big).is_ok());
        assert_eq!(
            // Reason: identity-diagonal input validated ok two asserts up.
            Covariance3::from_row_major(m).unwrap().diagonal(),
            [1.0, 1.0, 1.0]
        );
    }

    #[test]
    fn covariance_symmetry_uses_scaled_tolerance_and_all_off_diagonals() {
        let mut scaled = [0.0; 9];
        scaled[0] = 1.0e12;
        scaled[4] = 1.0e12;
        scaled[8] = 1.0e12;
        scaled[1] = 1.0;
        assert!(Covariance3::from_row_major(scaled).is_ok());

        let mut symmetric_off_diagonal = [0.0; 9];
        symmetric_off_diagonal[0] = 1.0;
        symmetric_off_diagonal[4] = 1.0;
        symmetric_off_diagonal[8] = 1.0;
        symmetric_off_diagonal[5] = 0.25;
        symmetric_off_diagonal[7] = 0.25;
        assert!(Covariance3::from_row_major(symmetric_off_diagonal).is_ok());

        let mut later_row_asymmetry = [0.0; 9];
        later_row_asymmetry[0] = 1.0;
        later_row_asymmetry[4] = 1.0;
        later_row_asymmetry[8] = 1.0;
        later_row_asymmetry[5] = 0.25;
        assert_eq!(
            Covariance3::from_row_major(later_row_asymmetry),
            Err(InvalidValue::NotSymmetric)
        );

        let mut negative_last_diagonal = [0.0; 9];
        negative_last_diagonal[8] = -1.0;
        assert_eq!(
            Covariance3::from_row_major(negative_last_diagonal),
            Err(InvalidValue::NegativeDiagonal)
        );

        let mut exact_tolerance = [0.0; 9];
        exact_tolerance[0] = 1.0;
        exact_tolerance[4] = 1.0;
        exact_tolerance[8] = 1.0;
        exact_tolerance[1] = 1e-9;
        assert!(Covariance3::from_row_major(exact_tolerance).is_ok());
    }
}
