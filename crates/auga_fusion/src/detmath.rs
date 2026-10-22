//! Floating-point helpers built only from IEEE 754 correctly rounded
//! operations (division, multiplication, addition, `sqrt`), so their results
//! do not depend on the platform's libm. They are not a promise of
//! cross-machine bit-exactness for every computed float.

/// Computes the Euclidean norm of three values without squaring their
/// original magnitudes.
pub(crate) fn norm3(x: f64, y: f64, z: f64) -> f64 {
    if x.is_nan() || y.is_nan() || z.is_nan() {
        return x + y + z;
    }
    if x.is_infinite() || y.is_infinite() || z.is_infinite() {
        return f64::INFINITY;
    }

    let ax = if x < 0.0 { -x } else { x };
    let ay = if y < 0.0 { -y } else { y };
    let az = if z < 0.0 { -z } else { z };
    let scale = if ax > ay {
        if ax > az { ax } else { az }
    } else if ay > az {
        ay
    } else {
        az
    };
    if scale == 0.0 {
        return 0.0;
    }

    let sx = x / scale;
    let sy = y / scale;
    let sz = z / scale;
    ((sx * sx + sy * sy + sz * sz).sqrt()) * scale
}

#[cfg(test)]
mod tests {
    use super::norm3;

    #[test]
    fn exact_pythagorean_norms() {
        assert_eq!(norm3(2.0, 3.0, 6.0), 7.0);
    }

    #[test]
    fn large_values_do_not_overflow_when_the_norm_is_finite() {
        assert!(norm3(2.0e200, 3.0e200, 6.0e200).is_finite());
    }

    #[test]
    fn zero_nan_and_infinity_semantics() {
        assert_eq!(norm3(0.0, -0.0, 0.0), 0.0);
        assert!(norm3(1.0, f64::NAN, 2.0).is_nan());
        assert_eq!(norm3(1.0, f64::NEG_INFINITY, 2.0), f64::INFINITY);
    }
}
