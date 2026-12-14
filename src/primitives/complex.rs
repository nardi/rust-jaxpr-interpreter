//! Elementwise functions of complex numbers that do not overflow for operands of a large
//! magnitude.
//!
//! The functions in `num_complex` use textbook formulas, in which an intermediate value can
//! overflow although the result is finite. This module contains formulas that do not have this
//! limit, for the division, the hyperbolic and trigonometric tangent and the inverse functions.

use num_complex::Complex;
use num_traits::{Float, FloatConst};

/// Divide two complex numbers with the method of Smith.
///
/// A result that is NaN in both parts is replaced by the limit that the C standard defines, if
/// an operand is infinite or the divisor is zero.
pub(super) fn divide_complex<T: Float>(dividend: Complex<T>, divisor: Complex<T>) -> Complex<T> {
    let quotient = if divisor.re.abs() >= divisor.im.abs() {
        let ratio = divisor.im / divisor.re;
        let denominator = divisor.re + divisor.im * ratio;
        Complex::new(
            (dividend.re + dividend.im * ratio) / denominator,
            (dividend.im - dividend.re * ratio) / denominator,
        )
    } else {
        let ratio = divisor.re / divisor.im;
        let denominator = divisor.im + divisor.re * ratio;
        Complex::new(
            (dividend.re * ratio + dividend.im) / denominator,
            (dividend.im * ratio - dividend.re) / denominator,
        )
    };
    if quotient.re.is_nan() && quotient.im.is_nan() {
        compute_quotient_limit(dividend, divisor)
    } else {
        quotient
    }
}

/// Return the limit of a quotient for an infinite operand or a divisor of zero, and NaN for all
/// other operands.
fn compute_quotient_limit<T: Float>(dividend: Complex<T>, divisor: Complex<T>) -> Complex<T> {
    // An infinite part becomes 1 and a finite part becomes 0, both with the sign of the part.
    let mark_infinite = |part: T| {
        let mark = if part.is_infinite() {
            T::one()
        } else {
            T::zero()
        };
        mark.copysign(part)
    };
    let is_finite = |number: Complex<T>| number.re.is_finite() && number.im.is_finite();
    let is_infinite = |number: Complex<T>| number.re.is_infinite() || number.im.is_infinite();
    if divisor.re.is_zero() && divisor.im.is_zero() {
        let infinity = T::infinity().copysign(divisor.re);
        Complex::new(infinity * dividend.re, infinity * dividend.im)
    } else if is_infinite(dividend) && is_finite(divisor) {
        let (re, im) = (mark_infinite(dividend.re), mark_infinite(dividend.im));
        Complex::new(
            T::infinity() * (re * divisor.re + im * divisor.im),
            T::infinity() * (im * divisor.re - re * divisor.im),
        )
    } else if is_infinite(divisor) && is_finite(dividend) {
        let (re, im) = (mark_infinite(divisor.re), mark_infinite(divisor.im));
        Complex::new(
            T::zero() * (dividend.re * re + dividend.im * im),
            T::zero() * (dividend.im * re - dividend.re * im),
        )
    } else {
        Complex::new(T::nan(), T::nan())
    }
}

/// Compute the hyperbolic tangent with the formula of Kahan.
pub(super) fn compute_complex_tanh<T: Float>(element: Complex<T>) -> Complex<T> {
    let two = T::one() + T::one();
    // Beyond this magnitude the real part of the result is 1 up to rounding. The square of the
    // hyperbolic sine is still finite at this magnitude.
    let limit = T::max_value().ln() / (two * two);
    if element.re.abs() > limit {
        let decay = two * (-element.re.abs()).exp();
        return Complex::new(
            T::one().copysign(element.re),
            (element.im.sin() * decay) * (element.im.cos() * decay),
        );
    }
    let tangent = element.im.tan();
    let secant_squared = T::one() + tangent * tangent;
    let sinh = element.re.sinh();
    let cosh = element.re.cosh();
    let denominator = T::one() + secant_squared * sinh * sinh;
    Complex::new(
        secant_squared * cosh * sinh / denominator,
        tangent / denominator,
    )
}

/// Compute the tangent, which is `-i tanh(i z)`.
pub(super) fn compute_complex_tan<T: Float>(element: Complex<T>) -> Complex<T> {
    rotate_back(compute_complex_tanh(rotate(element)))
}

/// Multiply a complex number by `i`.
fn rotate<T: Float>(element: Complex<T>) -> Complex<T> {
    Complex::new(-element.im, element.re)
}

/// Multiply a complex number by `-i`.
fn rotate_back<T: Float>(element: Complex<T>) -> Complex<T> {
    Complex::new(element.im, -element.re)
}

/// Return the square roots of `1 - z` and `1 + z`.
///
/// The imaginary parts keep the sign of a zero, which selects the side of a branch cut.
fn compute_shifted_square_roots<T: Float + FloatConst>(
    element: Complex<T>,
) -> (Complex<T>, Complex<T>) {
    (
        Complex::new(T::one() - element.re, -element.im).sqrt(),
        Complex::new(T::one() + element.re, element.im).sqrt(),
    )
}

/// Compute the arcsine with the formula of Kahan.
pub(super) fn compute_complex_asin<T: Float + FloatConst>(element: Complex<T>) -> Complex<T> {
    let (lower, upper) = compute_shifted_square_roots(element);
    Complex::new(
        element.re.atan2((lower * upper).re),
        (lower.conj() * upper).im.asinh(),
    )
}

/// Compute the arccosine with the formula of Kahan.
pub(super) fn compute_complex_acos<T: Float + FloatConst>(element: Complex<T>) -> Complex<T> {
    let two = T::one() + T::one();
    let (lower, upper) = compute_shifted_square_roots(element);
    Complex::new(
        two * lower.re.atan2(upper.re),
        (upper.conj() * lower).im.asinh(),
    )
}

/// Compute the inverse hyperbolic sine, which is `-i asin(i z)`.
pub(super) fn compute_complex_asinh<T: Float + FloatConst>(element: Complex<T>) -> Complex<T> {
    rotate_back(compute_complex_asin(rotate(element)))
}

/// Compute the inverse hyperbolic cosine, which is `i acos(z)` or `-i acos(z)`. The sign is the
/// one that returns a positive real part.
pub(super) fn compute_complex_acosh<T: Float + FloatConst>(element: Complex<T>) -> Complex<T> {
    let arccosine = compute_complex_acos(element);
    if arccosine.im.is_sign_negative() {
        rotate(arccosine)
    } else {
        rotate_back(arccosine)
    }
}

#[cfg(test)]
mod tests {
    //! Tests for the functions of complex numbers.

    use num_complex::{Complex, Complex64};

    use super::{
        compute_complex_acos, compute_complex_acosh, compute_complex_asin, compute_complex_asinh,
        compute_complex_tan, compute_complex_tanh, divide_complex,
    };

    /// Assert that two complex numbers have a relative difference of at most 1e-14.
    fn assert_close(actual: Complex64, expected: Complex64) {
        assert!(
            (actual - expected).norm() <= 1e-14 * expected.norm(),
            "{actual} differs from {expected}"
        );
    }

    /// Return whether the parts of two complex numbers are equal, with the sign of each zero.
    /// Every NaN is equal to every other NaN.
    fn has_same_parts(left: Complex64, right: Complex64) -> bool {
        let is_same = |left: f64, right: f64| {
            (left.is_nan() && right.is_nan())
                || (left == right && left.is_sign_negative() == right.is_sign_negative())
        };
        is_same(left.re, right.re) && is_same(left.im, right.im)
    }

    /// `divide_complex` returns finite quotients for operands whose squares overflow.
    #[test]
    fn quotient_of_large_operands_is_finite() {
        for scale in [1.0, 1e200, 1e-200] {
            for (divisor, expected) in [
                (Complex64::new(4.0, -3.0), Complex64::new(-0.08, 0.44)),
                (Complex64::new(-3.0, 4.0), Complex64::new(0.2, -0.4)),
            ] {
                let quotient = divide_complex(Complex64::new(1.0, 2.0) * scale, divisor * scale);
                assert_close(quotient, expected);
            }
        }
    }

    /// `divide_complex` returns the limits of the C standard for a zero or infinite operand.
    #[test]
    fn quotient_has_limits() {
        let infinity = f64::INFINITY;
        for (dividend, divisor, expected) in [
            ((1.0, -2.0), (0.0, 0.0), (infinity, -infinity)),
            ((1.0, 2.0), (-0.0, 0.0), (-infinity, -infinity)),
            ((infinity, infinity), (1.0, 0.0), (infinity, infinity)),
            ((infinity, f64::NAN), (1.0, 1.0), (infinity, -infinity)),
            ((1.0, 1.0), (infinity, infinity), (0.0, 0.0)),
            ((0.0, 0.0), (0.0, 0.0), (f64::NAN, f64::NAN)),
            ((f64::NAN, 0.0), (1.0, 1.0), (f64::NAN, f64::NAN)),
        ] {
            let quotient = divide_complex(
                Complex::new(dividend.0, dividend.1),
                Complex::new(divisor.0, divisor.1),
            );
            assert!(
                has_same_parts(quotient, Complex::new(expected.0, expected.1)),
                "{dividend:?} / {divisor:?} is {quotient}"
            );
        }
    }

    /// `compute_complex_tanh` and `compute_complex_tan` match the formulas in `num_complex` for
    /// small operands and are finite for large operands.
    #[test]
    fn tangents_do_not_overflow() {
        for element in [Complex64::new(0.5, -1.25), Complex64::new(-3.0, 0.75)] {
            assert_close(compute_complex_tanh(element), element.tanh());
            assert_close(compute_complex_tan(element), element.tan());
        }
        let large = compute_complex_tanh(Complex64::new(-800.0, 1.0));
        assert!(has_same_parts(large, Complex64::new(-1.0, 0.0)));
        let large = compute_complex_tan(Complex64::new(1.0, 800.0));
        assert!(has_same_parts(large, Complex64::new(0.0, 1.0)));
    }

    /// `compute_complex_asin`, `compute_complex_acos`, `compute_complex_asinh` and
    /// `compute_complex_acosh` match the formulas in `num_complex` for small operands.
    #[test]
    fn inverse_functions_match_formulas() {
        for element in [
            Complex64::new(0.5, -1.25),
            Complex64::new(-0.75, 0.5),
            Complex64::new(3.0, 2.0),
        ] {
            assert_close(compute_complex_asin(element), element.asin());
            assert_close(compute_complex_acos(element), element.acos());
            assert_close(compute_complex_asinh(element), element.asinh());
            assert_close(compute_complex_acosh(element), element.acosh());
        }
    }

    /// The imaginary part of the arcsine of a large number is the logarithm of twice its
    /// magnitude.
    #[test]
    fn inverse_functions_are_finite_for_large_operands() {
        let expected = 2f64.ln() + 200.0 * 10f64.ln();
        let element = Complex64::new(1e200, 0.0);
        let half_turn = std::f64::consts::FRAC_PI_2;
        assert_close(
            compute_complex_asin(element),
            Complex64::new(half_turn, expected),
        );
        assert_close(
            compute_complex_acosh(element),
            Complex64::new(expected, 0.0),
        );
        assert_close(
            compute_complex_asinh(element),
            Complex64::new(expected, 0.0),
        );
    }

    /// The sign of a zero imaginary part selects the side of the branch cut.
    #[test]
    fn signed_zeros_select_the_side_of_a_branch_cut() {
        let above = compute_complex_acos(Complex64::new(2.0, 0.0));
        let below = compute_complex_acos(Complex64::new(2.0, -0.0));
        assert!(above.im < 0.0);
        assert_eq!(below.im, -above.im);
        assert!(compute_complex_acosh(Complex64::new(-2.0, -0.0)).im < 0.0);
    }
}
