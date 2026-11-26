//! Real root isolation for small polynomials.

/// The roots in `(lo, hi)` at which a real polynomial changes sign, in ascending order.
///
/// `coefficients[i]` is the coefficient of `xⁱ`.
/// Roots where the polynomial only touches zero without changing sign (even multiplicity) are not returned.
///
/// The sign-changing roots of the derivative split `(lo, hi)` into intervals on which the polynomial is monotonic,
/// so each interval contains at most one root, which is then found by bisection to full `f64` precision.
pub fn sign_changing_roots(coefficients: &[f64], lo: f64, hi: f64) -> Vec<f64> {
    if coefficients.iter().skip(1).all(|&c| c == 0.0) {
        return Vec::new();
    }

    let derivative: Vec<f64> = coefficients
        .iter()
        .enumerate()
        .skip(1)
        .map(|(power, &c)| power as f64 * c)
        .collect();

    let mut breaks = vec![lo];
    breaks.extend(sign_changing_roots(&derivative, lo, hi));
    breaks.push(hi);

    breaks
        .windows(2)
        .filter_map(|window| match *window {
            [a, b] => bisect_root(coefficients, a, b),
            _ => None,
        })
        .collect()
}

fn evaluate(coefficients: &[f64], x: f64) -> f64 {
    coefficients.iter().rev().fold(0.0, |acc, &c| acc * x + c)
}

/// The root of a polynomial that is monotonic on `[lo, hi]`, if it changes sign there.
fn bisect_root(coefficients: &[f64], mut lo: f64, mut hi: f64) -> Option<f64> {
    let f_lo = evaluate(coefficients, lo);
    let f_hi = evaluate(coefficients, hi);
    if !(f_lo < 0.0 && 0.0 < f_hi || f_hi < 0.0 && 0.0 < f_lo) {
        return None;
    }

    // Terminates: the interval shrinks every iteration until `lo` and `hi` are adjacent floats.
    loop {
        let mid = f64::midpoint(lo, hi);
        if mid <= lo || hi <= mid {
            return Some(mid);
        }
        let f_mid = evaluate(coefficients, mid);
        if f_mid == 0.0 {
            return Some(mid);
        } else if (f_mid < 0.0) == (f_lo < 0.0) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_roots(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len(), "{actual:?} != {expected:?}");
        for (a, e) in std::iter::zip(actual, expected) {
            assert!((a - e).abs() < 1e-12, "{actual:?} != {expected:?}");
        }
    }

    #[test]
    fn simple_roots() {
        // (x - 1)(x - 2)(x - 3) = x³ - 6x² + 11x - 6
        let cubic = [-6.0, 11.0, -6.0, 1.0];
        assert_roots(&sign_changing_roots(&cubic, 0.0, 10.0), &[1.0, 2.0, 3.0]);
        assert_roots(&sign_changing_roots(&cubic, 1.5, 2.5), &[2.0]);
        assert_roots(&sign_changing_roots(&cubic, 3.5, 10.0), &[]);
    }

    #[test]
    fn touching_root_is_not_a_sign_change() {
        // (x - 1)²(x - 3) = x³ - 5x² + 7x - 3
        assert_roots(
            &sign_changing_roots(&[-3.0, 7.0, -5.0, 1.0], 0.0, 10.0),
            &[3.0],
        );
        // (x - 2)² + 1 has no real roots.
        assert_roots(&sign_changing_roots(&[5.0, -4.0, 1.0], -10.0, 10.0), &[]);
    }

    #[test]
    fn degenerate_polynomials() {
        assert_roots(&sign_changing_roots(&[], 0.0, 1.0), &[]);
        assert_roots(&sign_changing_roots(&[1.0], 0.0, 1.0), &[]);
        assert_roots(&sign_changing_roots(&[1.0, 0.0, 0.0, 0.0], 0.0, 1.0), &[]);
        // Trailing zero coefficients don't change the roots.
        assert_roots(
            &sign_changing_roots(&[1.0, -2.0, 0.0, 0.0], 0.0, 1.0),
            &[0.5],
        );
    }
}
