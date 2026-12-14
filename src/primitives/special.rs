//! Special functions that have no counterpart in the C library.
//!
//! Contains the regularized incomplete gamma functions and their derivative, the exponentially
//! scaled modified Bessel functions of order zero and one, the Hurwitz zeta function, the
//! polygamma function and the regularized incomplete beta function. The functions compute in
//! double precision. The `float32` primitives round the double precision result, so they can
//! differ from XLA by a few units in the last place, where XLA computes in single precision.

use std::f64::consts::PI;

use ndarray::{ArrayD, CowArray, IxDyn, Zip};
use num_traits::Float;
use pyo3::PyResult;

use super::unary::evaluate_digamma;
use crate::dtype::{DynValue, broadcast_shapes, unsupported_dtype_error};

/// The relative precision at which the series and the continued fractions stop.
const PRECISION: f64 = 1e-16;

/// The largest number of terms that a series or a continued fraction adds.
const MAXIMUM_TERMS: usize = 100_000;

/// A number with its derivative with respect to a parameter, for forward mode differentiation.
#[derive(Debug, Clone, Copy)]
struct Dual {
    /// The value.
    value: f64,
    /// The derivative of the value.
    derivative: f64,
}

impl Dual {
    /// Create a constant, which has the derivative zero.
    fn constant(value: f64) -> Self {
        Dual {
            value,
            derivative: 0.0,
        }
    }

    /// Return the sum of two numbers.
    fn add(self, other: Dual) -> Dual {
        Dual {
            value: self.value + other.value,
            derivative: self.derivative + other.derivative,
        }
    }

    /// Return the difference of two numbers.
    fn subtract(self, other: Dual) -> Dual {
        Dual {
            value: self.value - other.value,
            derivative: self.derivative - other.derivative,
        }
    }

    /// Return the product of two numbers.
    fn multiply(self, other: Dual) -> Dual {
        Dual {
            value: self.value * other.value,
            derivative: self.derivative * other.value + self.value * other.derivative,
        }
    }

    /// Return the quotient of two numbers.
    fn divide(self, other: Dual) -> Dual {
        let value = self.value / other.value;
        Dual {
            value,
            derivative: (self.derivative - value * other.derivative) / other.value,
        }
    }
}

/// Compute the regularized lower incomplete gamma function `P(a, x)` with its derivative with
/// respect to `a`, by the power series. The series converges quickly for `x < a + 1`.
fn lower_gamma_series(a: f64, x: f64) -> Dual {
    let shape = Dual {
        value: a,
        derivative: 1.0,
    };
    // The terms are `x^n / ((a + 1) ... (a + n))`, so each term multiplies by `x / (a + n)`.
    let mut term = Dual::constant(1.0);
    let mut sum = term;
    for step in 1..MAXIMUM_TERMS {
        let ratio = Dual::constant(x).divide(shape.add(Dual::constant(step as f64)));
        term = term.multiply(ratio);
        sum = sum.add(term);
        if term.value.abs() < sum.value.abs() * PRECISION {
            break;
        }
    }
    // The prefactor is `exp(a ln(x) - x - lgamma(a + 1))`, which has the derivative
    // `prefactor * (ln(x) - digamma(a + 1))`.
    let prefactor = (a * x.ln() - x - libm::lgamma(a + 1.0)).exp();
    let prefactor = Dual {
        value: prefactor,
        derivative: prefactor * (x.ln() - evaluate_digamma(a + 1.0)),
    };
    prefactor.multiply(sum)
}

/// Smallest magnitude that the continued fraction of Lentz allows for a value that it divides by.
const SMALLEST_DIVISOR: f64 = 1e-300;

/// Replace a value that is nearly zero by `SMALLEST_DIVISOR`, so that a division by it is finite.
fn avoid_zero(value: Dual) -> Dual {
    if value.value.abs() < SMALLEST_DIVISOR {
        Dual::constant(SMALLEST_DIVISOR)
    } else {
        value
    }
}

/// Compute the regularized upper incomplete gamma function `Q(a, x)` with its derivative with
/// respect to `a`, by the continued fraction of Lentz. The fraction converges quickly for
/// `x > a + 1`.
fn upper_gamma_fraction(a: f64, x: f64) -> Dual {
    let shape = Dual {
        value: a,
        derivative: 1.0,
    };
    let x = Dual::constant(x);
    let one = Dual::constant(1.0);
    // The first convergent is `1 / (x + 1 - a)`, and `coefficient` starts at a large value.
    let mut coefficient = Dual::constant(1.0 / SMALLEST_DIVISOR);
    let mut denominator = one.divide(avoid_zero(x.add(one).subtract(shape)));
    let mut fraction = denominator;
    for step in 1..MAXIMUM_TERMS {
        let step = step as f64;
        // The numerator is `-step * (step - a)` and the denominator grows by 2 at each step.
        let numerator = Dual::constant(-step).multiply(Dual::constant(step).subtract(shape));
        let offset = x.add(Dual::constant(2.0 * step + 1.0)).subtract(shape);
        let next_denominator = avoid_zero(offset.add(numerator.multiply(denominator)));
        coefficient = avoid_zero(offset.add(numerator.divide(coefficient)));
        denominator = one.divide(next_denominator);
        let change = coefficient.multiply(denominator);
        fraction = fraction.multiply(change);
        // A shape that is an integer makes the value converge early, so the derivative must
        // converge as well.
        if (change.value - 1.0).abs() < PRECISION && change.derivative.abs() < PRECISION {
            break;
        }
    }
    // The prefactor is `exp(a ln(x) - x - lgamma(a))`.
    let prefactor = (a * x.value.ln() - x.value - libm::lgamma(a)).exp();
    let prefactor = Dual {
        value: prefactor,
        derivative: prefactor * (x.value.ln() - evaluate_digamma(a)),
    };
    prefactor.multiply(fraction)
}

/// The kind of an incomplete gamma result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GammaKind {
    /// The regularized lower incomplete gamma function.
    Lower,
    /// The regularized upper incomplete gamma function.
    Upper,
}

/// Compute an incomplete gamma function and its derivative with respect to the shape `a`.
///
/// A negative `x`, a negative shape and a NaN operand give NaN. A shape of zero gives NaN at
/// `x = 0` and the limit of the function for a positive `x`. The function is zero (lower) or one
/// (upper) at `x = 0` and one (lower) or zero (upper) at infinity.
fn incomplete_gamma(kind: GammaKind, a: f64, x: f64) -> Dual {
    let not_a_number = Dual::constant(f64::NAN);
    if a.is_nan() || x.is_nan() || x < 0.0 || a < 0.0 || (a == 0.0 && x == 0.0) {
        return not_a_number;
    }
    let (at_zero, at_infinity) = match kind {
        GammaKind::Lower => (0.0, 1.0),
        GammaKind::Upper => (1.0, 0.0),
    };
    if x == 0.0 {
        return Dual::constant(at_zero);
    }
    if x.is_infinite() || a == 0.0 {
        return Dual::constant(at_infinity);
    }
    // The series is accurate for a small `x`, and the continued fraction for a large `x`. The
    // kind that the algorithm does not compute is its complement.
    let complement = |value: Dual| Dual {
        value: 1.0 - value.value,
        derivative: -value.derivative,
    };
    let (lower, upper) = if x > 1.0 && x > a {
        let upper = upper_gamma_fraction(a, x);
        (complement(upper), upper)
    } else {
        let lower = lower_gamma_series(a, x);
        (lower, complement(lower))
    };
    match kind {
        GammaKind::Lower => lower,
        GammaKind::Upper => upper,
    }
}

/// Compute `igamma`, the regularized lower incomplete gamma function.
pub(super) fn igamma(a: f64, x: f64) -> f64 {
    incomplete_gamma(GammaKind::Lower, a, x).value
}

/// Compute `igammac`, the regularized upper incomplete gamma function.
pub(super) fn igammac(a: f64, x: f64) -> f64 {
    incomplete_gamma(GammaKind::Upper, a, x).value
}

/// Return whether the derivative with respect to the shape is NaN for the operands. The
/// derivative is defined for a positive shape and for a finite `x` that is not negative. An
/// infinite shape is defined only for `x = 0`.
fn has_undefined_shape_derivative(a: f64, x: f64) -> bool {
    !(a > 0.0 && x >= 0.0 && x.is_finite() && (a.is_finite() || x == 0.0))
}

/// Compute `igamma_grad_a`, the derivative of `igamma` with respect to the shape.
pub(super) fn igamma_grad_a(a: f64, x: f64) -> f64 {
    if has_undefined_shape_derivative(a, x) {
        return f64::NAN;
    }
    incomplete_gamma(GammaKind::Lower, a, x).derivative
}

/// Compute `exp(-|x|) I0(x)`, where `I0` is the modified Bessel function of the first kind and
/// order zero.
pub(super) fn bessel_i0e(x: f64) -> f64 {
    bessel_scaled(x, 0)
}

/// Compute `exp(-|x|) I1(x)`, where `I1` is the modified Bessel function of the first kind and
/// order one.
pub(super) fn bessel_i1e(x: f64) -> f64 {
    bessel_scaled(x, 1)
}

/// The magnitude above which the asymptotic expansion replaces the power series of the Bessel
/// functions. The series has only positive terms, so it is accurate until the terms overflow.
const BESSEL_ASYMPTOTIC_START: f64 = 30.0;

/// Compute the scaled Bessel function of the given order, which is zero or one.
fn bessel_scaled(x: f64, order: u32) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let magnitude = x.abs();
    let scaled = if magnitude <= BESSEL_ASYMPTOTIC_START {
        // The power series is `sum (x / 2)^(2k + order) / (k! (k + order)!)`.
        let quarter = magnitude * magnitude / 4.0;
        let mut term = if order == 0 { 1.0 } else { magnitude / 2.0 };
        let mut sum = term;
        for step in 1..MAXIMUM_TERMS {
            let step = step as f64;
            term *= quarter / (step * (step + f64::from(order)));
            sum += term;
            if term < sum * PRECISION {
                break;
            }
        }
        sum * (-magnitude).exp()
    } else {
        // The asymptotic expansion is `exp(x) / sqrt(2 pi x) * sum a_k / x^k`.
        let mu = 4.0 * f64::from(order * order);
        let mut term = 1.0;
        let mut sum = 1.0;
        for step in 1..MAXIMUM_TERMS {
            let step = step as f64;
            let next = term * ((2.0 * step - 1.0).powi(2) - mu) / (8.0 * step * magnitude);
            if next.abs() >= term.abs() || next.abs() < sum.abs() * PRECISION {
                break;
            }
            term = next;
            sum += term;
        }
        sum / (2.0 * PI * magnitude).sqrt()
    };
    if order == 1 && x < 0.0 {
        -scaled
    } else {
        scaled
    }
}

/// The coefficients `(2k)! / B(2k)` of the Euler-Maclaurin formula for the Hurwitz zeta function,
/// where `B(2k)` is the Bernoulli number.
const ZETA_COEFFICIENTS: [f64; 12] = [
    12.0,
    -720.0,
    30240.0,
    -1209600.0,
    47900160.0,
    -1.892_437_580_318_379_2e9,
    7.47242496e10,
    -2.950_130_727_918_164e12,
    1.164_678_281_435_006_7e14,
    -4.597_978_722_407_473e15,
    1.815_210_540_194_354_6e17,
    -7.166_165_256_175_667e18,
];

/// Compute the Hurwitz zeta function `sum_{k >= 0} (k + q)^(-x)`.
///
/// The function is infinity at `x = 1` for every `q`, and NaN for `x < 1`, for an infinite `x`
/// and for an infinite `q`. A `q` that is an integer that is not positive gives infinity for an
/// even `x` and NaN for any other `x`. A negative `q` that is not an integer gives NaN for a
/// non-integer `x`.
pub(super) fn zeta(x: f64, q: f64) -> f64 {
    if x == 1.0 {
        return f64::INFINITY;
    }
    if x.is_nan() || q.is_nan() || x < 1.0 || x.is_infinite() || q == f64::INFINITY {
        return f64::NAN;
    }
    if q <= 0.0 {
        if q == q.floor() {
            return if x % 2.0 == 0.0 {
                f64::INFINITY
            } else {
                f64::NAN
            };
        }
        // The power of a negative base is real only for an integer exponent.
        if x != x.floor() {
            return f64::NAN;
        }
    }
    // The first terms are summed directly, and the Euler-Maclaurin formula adds the tail.
    let mut sum = q.powf(-x);
    let mut base = q;
    let mut term = 0.0;
    let mut count = 0;
    while count < 9 || base <= 9.0 {
        count += 1;
        base += 1.0;
        term = base.powf(-x);
        sum += term;
        if (term / sum).abs() < PRECISION {
            return sum;
        }
    }
    let width = base;
    sum += term * width / (x - 1.0);
    sum -= 0.5 * term;
    let mut factor = 1.0;
    let mut shift = 0.0;
    for coefficient in ZETA_COEFFICIENTS {
        factor *= x + shift;
        term /= width;
        let correction = factor * term / coefficient;
        sum += correction;
        if (correction / sum).abs() < PRECISION {
            break;
        }
        shift += 1.0;
        factor *= x + shift;
        term /= width;
        shift += 1.0;
    }
    sum
}

/// Compute the polygamma function of order `n`, which is the `n`-th derivative of the digamma
/// function. The order must be a non-negative integer, and other orders give NaN.
pub(super) fn polygamma(n: f64, x: f64) -> f64 {
    if n.is_nan() || x.is_nan() || n < 0.0 || n != n.floor() {
        return f64::NAN;
    }
    if n == 0.0 {
        return evaluate_digamma(x);
    }
    let sign = if n % 2.0 == 0.0 { -1.0 } else { 1.0 };
    sign * libm::lgamma(n + 1.0).exp() * zeta(n + 1.0, x)
}

/// Compute the regularized incomplete beta function `I_x(a, b)`.
///
/// The operands `a` and `b` must not be negative and `x` must be in the interval from 0 to 1.
/// Other operands give NaN. A zero or infinite `a` or `b` gives the limit of the function, except
/// when both are zero or both are infinite, which gives NaN.
pub(super) fn regularized_incomplete_beta(a: f64, b: f64, x: f64) -> f64 {
    let both_zero = a == 0.0 && b == 0.0;
    let both_infinite = a.is_infinite() && b.is_infinite();
    if a.is_nan()
        || b.is_nan()
        || x.is_nan()
        || a < 0.0
        || b < 0.0
        || !(0.0..=1.0).contains(&x)
        || both_zero
        || both_infinite
    {
        return f64::NAN;
    }
    if x == 0.0 || x == 1.0 {
        return x;
    }
    // The mass of the distribution moves to the end point that the zero or infinite shape favors.
    if a == 0.0 || b.is_infinite() {
        return 1.0;
    }
    if b == 0.0 || a.is_infinite() {
        return 0.0;
    }
    let log_front =
        libm::lgamma(a + b) - libm::lgamma(a) - libm::lgamma(b) + a * x.ln() + b * (-x).ln_1p();
    // The continued fraction converges quickly for `x < (a + 1) / (a + b + 2)`, and the symmetry
    // `I_x(a, b) = 1 - I_(1 - x)(b, a)` covers the other values.
    if x < (a + 1.0) / (a + b + 2.0) {
        log_front.exp() * beta_fraction(a, b, x) / a
    } else {
        1.0 - log_front.exp() * beta_fraction(b, a, 1.0 - x) / b
    }
}

/// Evaluate the continued fraction of the incomplete beta function with the method of Lentz.
fn beta_fraction(a: f64, b: f64, x: f64) -> f64 {
    let tiny = 1e-300;
    let clamp = |value: f64| if value.abs() < tiny { tiny } else { value };
    let mut coefficient = 1.0;
    let mut denominator = 1.0 / clamp(1.0 - (a + b) * x / (a + 1.0));
    let mut fraction = denominator;
    for step in 1..MAXIMUM_TERMS {
        let step = step as f64;
        let double_step = 2.0 * step;
        // The even coefficient of the fraction.
        let even = step * (b - step) * x / ((a + double_step - 1.0) * (a + double_step));
        denominator = 1.0 / clamp(1.0 + even * denominator);
        coefficient = clamp(1.0 + even / coefficient);
        fraction *= denominator * coefficient;
        // The odd coefficient of the fraction.
        let odd = -(a + step) * (a + b + step) * x / ((a + double_step) * (a + double_step + 1.0));
        denominator = 1.0 / clamp(1.0 + odd * denominator);
        coefficient = clamp(1.0 + odd / coefficient);
        let change = denominator * coefficient;
        fraction *= change;
        if (change - 1.0).abs() < PRECISION {
            break;
        }
    }
    fraction
}

/// Apply a function on double precision numbers to a float of any width.
///
/// The `float32` operands are widened to double precision before the function and the result is
/// rounded to the width of the operands.
pub(super) fn through_double<T: Float>(function: impl Fn(f64) -> f64, value: T) -> T {
    T::from(function(value.to_f64().expect("A float converts to f64."))).expect("f64 converts.")
}

/// Apply a function on two double precision numbers to two floats of any width.
pub(super) fn through_double_pair<T: Float>(
    function: impl Fn(f64, f64) -> f64,
    first: T,
    second: T,
) -> T {
    T::from(function(
        first.to_f64().expect("A float converts to f64."),
        second.to_f64().expect("A float converts to f64."),
    ))
    .expect("f64 converts.")
}

/// The `regularized_incomplete_beta` primitive, which has no parameters.
///
/// The operands are `a`, `b` and `x`. Each is a scalar or an array with the common shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegularizedIncompleteBeta;

impl RegularizedIncompleteBeta {
    /// Compute the function for each triple of broadcast elements and return the owned result.
    pub fn evaluate<'r>(self, a: &DynValue, b: &DynValue, x: &DynValue) -> PyResult<DynValue<'r>> {
        let name = "regularized_incomplete_beta";
        match (a, b, x) {
            (DynValue::F32(a), DynValue::F32(b), DynValue::F32(x)) => {
                Ok(DynValue::F32(beta_array(name, a, b, x)?.into()))
            }
            (DynValue::F64(a), DynValue::F64(b), DynValue::F64(x)) => {
                Ok(DynValue::F64(beta_array(name, a, b, x)?.into()))
            }
            (a, _, _) => Err(unsupported_dtype_error(name, a)),
        }
    }
}

/// Compute the incomplete beta function for broadcast arrays of one float type.
fn beta_array<T: Float>(
    name: &str,
    a: &CowArray<T, IxDyn>,
    b: &CowArray<T, IxDyn>,
    x: &CowArray<T, IxDyn>,
) -> PyResult<ArrayD<T>> {
    let mut shape = broadcast_shapes(name, a.shape(), b.shape())?;
    shape = broadcast_shapes(name, &shape, x.shape())?;
    let broadcast = |array: &CowArray<'_, T, IxDyn>| {
        array
            .broadcast(shape.as_slice())
            .expect("The shape is a broadcast of the operand shape.")
            .to_owned()
    };
    let (a, b, x) = (broadcast(a), broadcast(b), broadcast(x));
    Ok(Zip::from(&a).and(&b).and(&x).map_collect(|&a, &b, &x| {
        T::from(regularized_incomplete_beta(
            a.to_f64().expect("A float converts to f64."),
            b.to_f64().expect("A float converts to f64."),
            x.to_f64().expect("A float converts to f64."),
        ))
        .expect("f64 converts.")
    }))
}

#[cfg(test)]
mod tests {
    //! Tests for the special functions.

    use ndarray::array;
    use pyo3::Python;

    use super::*;

    /// Assert that two numbers have a relative difference below `tolerance`.
    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance * expected.abs(),
            "{actual} differs from {expected}"
        );
    }

    /// `through_double` and `through_double_pair` apply a function on `f64` to a float of any
    /// width, and the result has the width of the operands.
    #[test]
    fn through_double_applies_a_function_on_f64() {
        let square: f32 = through_double(|value| value * value, 3.0f32);
        assert_eq!(square, 9.0);
        let sum: f32 = through_double_pair(|first, second| first + second, 1.5f32, 2.0);
        assert_eq!(sum, 3.5);
        assert_eq!(through_double(f64::sqrt, 4.0f64), 2.0);
    }

    /// The incomplete gamma functions have the closed forms of the shapes 1 and one half.
    #[test]
    fn incomplete_gamma_matches_closed_forms() {
        for x in [0.1, 0.9, 1.5, 4.0, 25.0] {
            assert_close(igamma(1.0, x), 1.0 - (-x).exp(), 1e-13);
            assert_close(igammac(1.0, x), (-x).exp(), 1e-13);
            assert_close(igamma(0.5, x), libm::erf(x.sqrt()), 1e-13);
        }
    }

    /// The incomplete gamma functions return NaN or the limits outside the interior of the domain.
    #[test]
    fn incomplete_gamma_boundaries() {
        assert!(igamma(-1.0, 1.0).is_nan());
        assert!(igamma(1.0, -1.0).is_nan());
        assert!(igamma(f64::NAN, 1.0).is_nan());
        assert!(igamma(1.0, f64::NAN).is_nan());
        assert!(igamma(0.0, 0.0).is_nan());
        assert_eq!(igamma(2.0, 0.0), 0.0);
        assert_eq!(igammac(2.0, 0.0), 1.0);
        assert_eq!(igamma(2.0, f64::INFINITY), 1.0);
        assert_eq!(igammac(2.0, f64::INFINITY), 0.0);
        assert_eq!(igamma(0.0, 3.0), 1.0);
        assert_eq!(igammac(0.0, 3.0), 0.0);
    }

    /// The derivative with respect to the shape matches a central difference.
    #[test]
    fn shape_derivative_matches_finite_difference() {
        for (a, x) in [(1.0, 2.0), (0.5, 0.3), (3.0, 10.0), (2.5, 1.0)] {
            let step = 1e-6;
            let difference = (igamma(a + step, x) - igamma(a - step, x)) / (2.0 * step);
            assert_close(igamma_grad_a(a, x), difference, 1e-6);
        }
    }

    /// A value that is nearly zero is replaced and other values stay the same.
    #[test]
    fn avoid_zero_replaces_nearly_zero_values() {
        assert_eq!(avoid_zero(Dual::constant(0.0)).value, SMALLEST_DIVISOR);
        assert_eq!(avoid_zero(Dual::constant(2.0)).value, 2.0);
    }

    /// `igamma_grad_a` returns NaN where the shape derivative is undefined and zero at `x = 0`.
    #[test]
    fn shape_derivative_boundaries() {
        assert!(igamma_grad_a(0.0, 1.0).is_nan());
        assert!(igamma_grad_a(1.0, f64::INFINITY).is_nan());
        assert!(igamma_grad_a(f64::INFINITY, 1.0).is_nan());
        assert!(igamma_grad_a(1.0, -1.0).is_nan());
        assert_eq!(igamma_grad_a(2.0, 0.0), 0.0);
        assert_eq!(igamma_grad_a(f64::INFINITY, 0.0), 0.0);
    }

    /// The scaled Bessel functions match their values from the literature, in the series range
    /// and the asymptotic range.
    #[test]
    fn scaled_bessel_functions_match_known_values() {
        assert_eq!(bessel_i0e(0.0), 1.0);
        assert_eq!(bessel_i1e(0.0), 0.0);
        assert_close(bessel_i0e(1.0), 0.465_759_607_593_640_4, 1e-12);
        assert_close(bessel_i1e(1.0), 0.207_910_415_349_708_44, 1e-12);
        assert_close(bessel_i0e(-1.0), bessel_i0e(1.0), 1e-15);
        assert_close(bessel_i1e(-1.0), -bessel_i1e(1.0), 1e-15);
        // Both ranges meet at the boundary of the series.
        let boundary = BESSEL_ASYMPTOTIC_START;
        assert_close(bessel_i0e(boundary + 1e-9), bessel_i0e(boundary), 1e-9);
        assert_close(bessel_i1e(boundary + 1e-9), bessel_i1e(boundary), 1e-9);
        assert_close(bessel_i0e(1e4), 1.0 / (2.0 * PI * 1e4).sqrt(), 1e-3);
    }

    /// The zeta function matches the Riemann zeta values and the Hurwitz shift relation.
    #[test]
    fn zeta_matches_known_values() {
        assert_close(zeta(2.0, 1.0), PI * PI / 6.0, 1e-14);
        assert_close(zeta(4.0, 1.0), PI.powi(4) / 90.0, 1e-14);
        assert_close(zeta(3.0, 2.5), zeta(3.0, 1.5) - 1.5_f64.powi(-3), 1e-13);
        // The sum of two terms needs the Euler-Maclaurin terms for a large `q`.
        assert_close(zeta(2.0, 1e4), 1.0 / 1e4 + 0.5 / 1e8, 1e-6);
    }

    /// The zeta function has a pole at `x = 1` and is NaN or infinite at the other special cases.
    #[test]
    fn zeta_special_cases() {
        assert_eq!(zeta(1.0, 2.0), f64::INFINITY);
        assert_eq!(zeta(1.0, f64::NAN), f64::INFINITY);
        assert!(zeta(0.5, 2.0).is_nan());
        assert!(zeta(f64::NAN, 2.0).is_nan());
        assert!(zeta(2.0, f64::NAN).is_nan());
        assert!(zeta(f64::INFINITY, 2.0).is_nan());
        assert!(zeta(2.0, f64::INFINITY).is_nan());
        assert_eq!(zeta(2.0, -3.0), f64::INFINITY);
        assert!(zeta(3.0, -3.0).is_nan());
        assert!(zeta(2.5, -1.5).is_nan());
        assert_close(zeta(3.0, -1.5), 0.118_102_025_820_864_13, 1e-10);
    }

    /// The polygamma function matches the known values of the trigamma and the order zero case.
    #[test]
    fn polygamma_matches_known_values() {
        assert_close(polygamma(1.0, 1.0), PI * PI / 6.0, 1e-14);
        assert_close(polygamma(2.0, 1.0), -2.0 * 1.202_056_903_159_594_3, 1e-13);
        assert_close(polygamma(0.0, 1.0), -0.577_215_664_901_532_9, 1e-13);
        assert!(polygamma(0.5, 1.0).is_nan());
        assert!(polygamma(-1.0, 1.0).is_nan());
        assert!(polygamma(1.0, f64::NAN).is_nan());
        assert!(polygamma(f64::NAN, 1.0).is_nan());
    }

    /// The incomplete beta function has closed forms for the shapes 1 and returns the limits at
    /// the boundaries of its domain.
    #[test]
    fn incomplete_beta_matches_closed_forms_and_boundaries() {
        for x in [0.1, 0.5, 0.95] {
            assert_close(regularized_incomplete_beta(1.0, 1.0, x), x, 1e-13);
            assert_close(regularized_incomplete_beta(2.0, 1.0, x), x * x, 1e-13);
            assert_close(
                regularized_incomplete_beta(1.0, 2.0, x),
                1.0 - (1.0 - x).powi(2),
                1e-13,
            );
        }
        // The symmetry relation is used above the mean of the distribution.
        assert_close(
            regularized_incomplete_beta(3.0, 5.0, 0.9),
            1.0 - regularized_incomplete_beta(5.0, 3.0, 0.1),
            1e-13,
        );
        assert_eq!(regularized_incomplete_beta(2.0, 3.0, 0.0), 0.0);
        assert_eq!(regularized_incomplete_beta(2.0, 3.0, 1.0), 1.0);
        assert_eq!(regularized_incomplete_beta(0.0, 3.0, 0.5), 1.0);
        assert_eq!(regularized_incomplete_beta(2.0, f64::INFINITY, 0.5), 1.0);
        assert_eq!(regularized_incomplete_beta(2.0, 0.0, 0.5), 0.0);
        assert_eq!(regularized_incomplete_beta(f64::INFINITY, 3.0, 0.5), 0.0);
        for (a, b, x) in [
            (0.0, 0.0, 0.5),
            (f64::INFINITY, f64::INFINITY, 0.5),
            (-1.0, 1.0, 0.5),
            (1.0, -1.0, 0.5),
            (1.0, 1.0, -0.1),
            (1.0, 1.0, 1.1),
            (f64::NAN, 1.0, 0.5),
            (1.0, f64::NAN, 0.5),
            (1.0, 1.0, f64::NAN),
        ] {
            assert!(regularized_incomplete_beta(a, b, x).is_nan());
        }
    }

    /// The `regularized_incomplete_beta` primitive broadcasts its operands, and raises an error
    /// for integer operands and for operands with incompatible shapes.
    #[test]
    fn beta_primitive_broadcasts_and_rejects_invalid_operands() {
        Python::initialize();
        let value = |values: &[f64]| {
            DynValue::F64(ndarray::Array1::from(values.to_vec()).into_dyn().into())
        };
        let scalar = DynValue::F64(array![2.0_f64].into_dyn().into());
        let result = RegularizedIncompleteBeta
            .evaluate(&scalar, &scalar, &value(&[0.25, 0.5]))
            .unwrap();
        assert_eq!(result.shape(), &[2]);
        let single = DynValue::F32(array![2.0_f32].into_dyn().into());
        assert!(
            RegularizedIncompleteBeta
                .evaluate(&single, &single, &single)
                .is_ok()
        );
        let integer = DynValue::I32(array![2_i32].into_dyn().into());
        assert!(
            RegularizedIncompleteBeta
                .evaluate(&integer, &scalar, &scalar)
                .is_err()
        );
        assert!(
            RegularizedIncompleteBeta
                .evaluate(&value(&[1.0, 2.0]), &value(&[1.0, 2.0, 3.0]), &scalar)
                .is_err()
        );
    }
}
