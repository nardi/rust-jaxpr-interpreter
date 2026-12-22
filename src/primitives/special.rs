//! Special functions that have no counterpart in the C library.
//!
//! Contains the regularized incomplete gamma functions and their derivative, and the exponentially
//! scaled modified Bessel functions of order zero and one. It also contains the Hurwitz zeta
//! function, the polygamma function and the regularized incomplete beta function. The functions
//! compute in double precision. The `float32` primitives round the double precision result. XLA
//! computes in single precision, so the results can differ by a few units in the last place.

use std::f64::consts::PI;

use ndarray::{ArrayD, CowArray, IxDyn, Zip};
use pyo3::PyResult;

use super::unary::evaluate_digamma;
use crate::dtype::{DynValue, broadcast_shapes, create_unsupported_dtype_error};

/// A float type of the operands and the result of a special function.
///
/// Each function computes in double precision and rounds the result to this type.
pub(crate) trait SpecialFloat: Copy {
    /// The relative size of a term below which a series or a continued fraction stops.
    ///
    /// The value for `f32` is larger, because the result is rounded to single precision.
    const TOLERANCE: f64;

    /// Convert the float to double precision.
    fn to_double(self) -> f64;

    /// Round a double precision number to this type.
    fn from_double(value: f64) -> Self;
}

impl SpecialFloat for f32 {
    const TOLERANCE: f64 = 1e-10;

    fn to_double(self) -> f64 {
        f64::from(self)
    }

    fn from_double(value: f64) -> Self {
        value as f32
    }
}

impl SpecialFloat for f64 {
    const TOLERANCE: f64 = 1e-16;

    fn to_double(self) -> f64 {
        self
    }

    fn from_double(value: f64) -> Self {
        value
    }
}

/// The largest number of terms that a series or a continued fraction adds.
const MAXIMUM_TERMS: usize = 100_000;

/// Arithmetic on a value that can have a derivative with respect to one parameter.
///
/// The series and the continued fractions are generic over this trait. The implementation for
/// `f64` computes only the value, and the implementation for `Dual` also computes the derivative.
pub(crate) trait Differentiable: Copy {
    /// Create a number from its value and a function that computes its derivative.
    fn from_parts(value: f64, compute_derivative: impl FnOnce() -> f64) -> Self;

    /// Return the value.
    fn value(self) -> f64;

    /// Return the derivative, which is zero for a type without a derivative.
    fn derivative(self) -> f64;

    /// Return the sum of two numbers.
    fn add(self, other: Self) -> Self;

    /// Return the difference of two numbers.
    fn subtract(self, other: Self) -> Self;

    /// Return the product of two numbers.
    fn multiply(self, other: Self) -> Self;

    /// Return the quotient of two numbers.
    fn divide(self, other: Self) -> Self;

    /// Create a constant, which has the derivative zero.
    fn create_constant(value: f64) -> Self {
        Self::from_parts(value, || 0.0)
    }

    /// Create the parameter of the differentiation, which has the derivative one.
    fn create_parameter(value: f64) -> Self {
        Self::from_parts(value, || 1.0)
    }
}

impl Differentiable for f64 {
    fn from_parts(value: f64, _compute_derivative: impl FnOnce() -> f64) -> Self {
        value
    }

    fn value(self) -> f64 {
        self
    }

    fn derivative(self) -> f64 {
        0.0
    }

    fn add(self, other: Self) -> Self {
        self + other
    }

    fn subtract(self, other: Self) -> Self {
        self - other
    }

    fn multiply(self, other: Self) -> Self {
        self * other
    }

    fn divide(self, other: Self) -> Self {
        self / other
    }
}

/// A number with its derivative with respect to a parameter, for forward mode differentiation.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Dual {
    /// The value.
    value: f64,
    /// The derivative of the value.
    derivative: f64,
}

impl Differentiable for Dual {
    fn from_parts(value: f64, compute_derivative: impl FnOnce() -> f64) -> Self {
        Dual {
            value,
            derivative: compute_derivative(),
        }
    }

    fn value(self) -> f64 {
        self.value
    }

    fn derivative(self) -> f64 {
        self.derivative
    }

    fn add(self, other: Self) -> Self {
        Dual {
            value: self.value + other.value,
            derivative: self.derivative + other.derivative,
        }
    }

    fn subtract(self, other: Self) -> Self {
        Dual {
            value: self.value - other.value,
            derivative: self.derivative - other.derivative,
        }
    }

    fn multiply(self, other: Self) -> Self {
        Dual {
            value: self.value * other.value,
            derivative: self.derivative * other.value + self.value * other.derivative,
        }
    }

    fn divide(self, other: Self) -> Self {
        let value = self.value / other.value;
        Dual {
            value,
            derivative: (self.derivative - value * other.derivative) / other.value,
        }
    }
}

/// Compute the regularized lower incomplete gamma function `P(a, x)` with its derivative with
/// respect to `a`, by the power series. The series converges quickly for `x < a + 1`.
fn evaluate_lower_gamma_series<N: Differentiable>(a: f64, x: f64, tolerance: f64) -> N {
    let shape = N::create_parameter(a);
    // The terms are `x^n / ((a + 1) ... (a + n))`, so each term multiplies by `x / (a + n)`.
    let mut term = N::create_constant(1.0);
    let mut sum = term;
    for step in 1..MAXIMUM_TERMS {
        let ratio = N::create_constant(x).divide(shape.add(N::create_constant(step as f64)));
        term = term.multiply(ratio);
        sum = sum.add(term);
        if term.value().abs() < sum.value().abs() * tolerance {
            break;
        }
    }
    // The prefactor is `exp(a ln(x) - x - lgamma(a + 1))`, which has the derivative
    // `prefactor * (ln(x) - digamma(a + 1))`.
    let prefactor = (a * x.ln() - x - libm::lgamma(a + 1.0)).exp();
    N::from_parts(prefactor, || {
        prefactor * (x.ln() - evaluate_digamma(a + 1.0))
    })
    .multiply(sum)
}

/// Smallest magnitude that the continued fraction of Lentz allows for a value that it divides by.
pub(crate) const SMALLEST_DIVISOR: f64 = 1e-300;

/// Replace a value that is nearly zero by `SMALLEST_DIVISOR`, so that a division by it is finite.
pub(crate) fn avoid_zero<N: Differentiable>(value: N) -> N {
    if value.value().abs() < SMALLEST_DIVISOR {
        N::create_constant(SMALLEST_DIVISOR)
    } else {
        value
    }
}

/// Compute the regularized upper incomplete gamma function `Q(a, x)` with its derivative with
/// respect to `a`, by the continued fraction of Lentz. The fraction converges quickly for
/// `x > a + 1`.
fn evaluate_upper_gamma_fraction<N: Differentiable>(a: f64, x: f64, tolerance: f64) -> N {
    let shape = N::create_parameter(a);
    let argument = N::create_constant(x);
    let one = N::create_constant(1.0);
    // The first convergent is `1 / (x + 1 - a)`, and `coefficient` starts at a large value.
    let mut coefficient = N::create_constant(1.0 / SMALLEST_DIVISOR);
    let mut denominator = one.divide(avoid_zero(argument.add(one).subtract(shape)));
    let mut fraction = denominator;
    for step in 1..MAXIMUM_TERMS {
        let step = step as f64;
        // The numerator is `-step * (step - a)` and the denominator grows by 2 at each step.
        let numerator =
            N::create_constant(-step).multiply(N::create_constant(step).subtract(shape));
        let offset = argument
            .add(N::create_constant(2.0 * step + 1.0))
            .subtract(shape);
        let next_denominator = avoid_zero(offset.add(numerator.multiply(denominator)));
        coefficient = avoid_zero(offset.add(numerator.divide(coefficient)));
        denominator = one.divide(next_denominator);
        let change = coefficient.multiply(denominator);
        fraction = fraction.multiply(change);
        // A shape that is an integer makes the value converge early, so the derivative must
        // converge as well.
        if (change.value() - 1.0).abs() < tolerance && change.derivative().abs() < tolerance {
            break;
        }
    }
    // The prefactor is `exp(a ln(x) - x - lgamma(a))`.
    let prefactor = (a * x.ln() - x - libm::lgamma(a)).exp();
    N::from_parts(prefactor, || prefactor * (x.ln() - evaluate_digamma(a))).multiply(fraction)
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
/// The result is NaN for a negative `x`, a negative shape and a NaN operand. For a shape of zero,
/// the result is NaN at `x = 0` and the limit of the function for a positive `x`. The function is
/// zero (lower) or one (upper) at `x = 0` and one (lower) or zero (upper) at infinity.
fn evaluate_incomplete_gamma<N: Differentiable>(
    kind: GammaKind,
    a: f64,
    x: f64,
    tolerance: f64,
) -> N {
    let not_a_number = N::create_constant(f64::NAN);
    if a.is_nan() || x.is_nan() || x < 0.0 || a < 0.0 || (a == 0.0 && x == 0.0) {
        return not_a_number;
    }
    let (at_zero, at_infinity) = match kind {
        GammaKind::Lower => (0.0, 1.0),
        GammaKind::Upper => (1.0, 0.0),
    };
    if x == 0.0 {
        return N::create_constant(at_zero);
    }
    if x.is_infinite() || a == 0.0 {
        return N::create_constant(at_infinity);
    }
    // The series is accurate for a small `x`, and the continued fraction for a large `x`. The
    // kind that the algorithm does not compute is its complement.
    let complement = |value: N| N::create_constant(1.0).subtract(value);
    let (lower, upper) = if x > 1.0 && x > a {
        let upper = evaluate_upper_gamma_fraction(a, x, tolerance);
        (complement(upper), upper)
    } else {
        let lower = evaluate_lower_gamma_series(a, x, tolerance);
        (lower, complement(lower))
    };
    // A probability is between zero and one. For a very large shape the series stops at
    // `MAXIMUM_TERMS` and the prefactor loses all digits, so the value can be outside this range.
    // The clamped value is not accurate in that case. The accuracy limit is the same for the
    // reference implementation in `jax.lax`.
    let clamp = |result: N| N::from_parts(result.value().clamp(0.0, 1.0), || result.derivative());
    match kind {
        GammaKind::Lower => clamp(lower),
        GammaKind::Upper => clamp(upper),
    }
}

/// Compute `igamma`, the regularized lower incomplete gamma function.
pub(super) fn igamma(a: f64, x: f64, tolerance: f64) -> f64 {
    evaluate_incomplete_gamma(GammaKind::Lower, a, x, tolerance)
}

/// Compute `igammac`, the regularized upper incomplete gamma function.
pub(super) fn igammac(a: f64, x: f64, tolerance: f64) -> f64 {
    evaluate_incomplete_gamma(GammaKind::Upper, a, x, tolerance)
}

/// Return whether the derivative with respect to the shape is NaN for the operands. The
/// derivative is defined for a positive shape and for a finite `x` that is not negative. An
/// infinite shape is defined only for `x = 0`.
fn has_undefined_shape_derivative(a: f64, x: f64) -> bool {
    !(a > 0.0 && x >= 0.0 && x.is_finite() && (a.is_finite() || x == 0.0))
}

/// Compute `igamma_grad_a`, the derivative of `igamma` with respect to the shape.
pub(super) fn igamma_grad_a(a: f64, x: f64, tolerance: f64) -> f64 {
    if has_undefined_shape_derivative(a, x) {
        return f64::NAN;
    }
    evaluate_incomplete_gamma::<Dual>(GammaKind::Lower, a, x, tolerance).derivative
}

/// Compute `exp(-|x|) I0(x)`, where `I0` is the modified Bessel function of the first kind and
/// order zero.
pub(super) fn bessel_i0e(x: f64, tolerance: f64) -> f64 {
    evaluate_scaled_bessel(x, 0, tolerance)
}

/// Compute `exp(-|x|) I1(x)`, where `I1` is the modified Bessel function of the first kind and
/// order one.
pub(super) fn bessel_i1e(x: f64, tolerance: f64) -> f64 {
    evaluate_scaled_bessel(x, 1, tolerance)
}

/// The magnitude above which the asymptotic expansion replaces the power series of the Bessel
/// functions. The series has only positive terms, so it is accurate until the terms overflow.
pub(crate) const BESSEL_ASYMPTOTIC_START: f64 = 30.0;

/// Compute the scaled Bessel function of the given order, which is zero or one.
fn evaluate_scaled_bessel(x: f64, order: u32, tolerance: f64) -> f64 {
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
            if term < sum * tolerance {
                break;
            }
        }
        sum * (-magnitude).exp()
    } else {
        // The asymptotic expansion is `exp(x) / sqrt(2 pi x) * sum a_k / x^k`.
        let mu = 4.0 * f64::from(order * order);
        let mut term = 1.0;
        let mut sum: f64 = 1.0;
        for step in 1..MAXIMUM_TERMS {
            let step = step as f64;
            let next = term * ((2.0 * step - 1.0).powi(2) - mu) / (8.0 * step * magnitude);
            if next.abs() >= term.abs() || next.abs() < sum.abs() * tolerance {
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
/// The function returns infinity at `x = 1` for every `q`. If `q` is zero or a negative integer, it
/// returns infinity for an even `x` and NaN for any other `x`. For any other `q` it returns NaN if
/// `x < 1`, or if `x` or `q` is infinite. It also returns NaN if `q` is negative and `x` is not an
/// integer.
pub(super) fn zeta(x: f64, q: f64, tolerance: f64) -> f64 {
    if x == 1.0 {
        return f64::INFINITY;
    }
    if q <= 0.0 && q == q.floor() {
        return if x % 2.0 == 0.0 {
            f64::INFINITY
        } else {
            f64::NAN
        };
    }
    // The power of a negative base is real only for an integer exponent.
    let is_undefined_power = q < 0.0 && x != x.floor();
    if x.is_nan()
        || q.is_nan()
        || x < 1.0
        || x.is_infinite()
        || q.is_infinite()
        || is_undefined_power
    {
        return f64::NAN;
    }
    // The first terms are summed directly, and the Euler-Maclaurin formula adds the tail. The
    // tolerance for `f32` needs fewer direct terms.
    let direct_terms = if tolerance > f64::TOLERANCE { 4 } else { 9 };
    let mut sum = q.powf(-x);
    let mut base = q;
    let mut term = 0.0;
    let mut count = 0;
    while count < direct_terms || base <= f64::from(direct_terms) {
        count += 1;
        base += 1.0;
        term = base.powf(-x);
        sum += term;
        if (term / sum).abs() < tolerance {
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
        if (correction / sum).abs() < tolerance {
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
/// function. The order must be a non-negative integer, and the result for another order is NaN.
pub(super) fn polygamma(n: f64, x: f64, tolerance: f64) -> f64 {
    if n.is_nan() || x.is_nan() || n < 0.0 || n != n.floor() {
        return f64::NAN;
    }
    if n == 0.0 {
        return evaluate_digamma(x);
    }
    let sign = if n % 2.0 == 0.0 { -1.0 } else { 1.0 };
    sign * libm::lgamma(n + 1.0).exp() * zeta(n + 1.0, x, tolerance)
}

/// Compute the regularized incomplete beta function `I_x(a, b)`.
///
/// The operands `a` and `b` must not be negative and `x` must be in the interval from 0 to 1. The
/// result for other operands is NaN. For a zero or infinite `a` or `b`, the result is the limit of
/// the function. If both are zero or both are infinite, the result is NaN.
pub(super) fn regularized_incomplete_beta(a: f64, b: f64, x: f64, tolerance: f64) -> f64 {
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
    // The whole probability is at 0 for a zero `a` or an infinite `b`, and at 1 for a zero `b` or
    // an infinite `a`.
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
        log_front.exp() * evaluate_beta_fraction(a, b, x, tolerance) / a
    } else {
        1.0 - log_front.exp() * evaluate_beta_fraction(b, a, 1.0 - x, tolerance) / b
    }
}

/// Evaluate the continued fraction of the incomplete beta function with the method of Lentz.
fn evaluate_beta_fraction(a: f64, b: f64, x: f64, tolerance: f64) -> f64 {
    let mut coefficient = 1.0;
    let mut denominator = 1.0 / avoid_zero(1.0 - (a + b) * x / (a + 1.0));
    let mut fraction = denominator;
    for step in 1..MAXIMUM_TERMS {
        let step = step as f64;
        let double_step = 2.0 * step;
        // The even coefficient of the fraction.
        let even = step * (b - step) * x / ((a + double_step - 1.0) * (a + double_step));
        denominator = 1.0 / avoid_zero(1.0 + even * denominator);
        coefficient = avoid_zero(1.0 + even / coefficient);
        fraction *= denominator * coefficient;
        // The odd coefficient of the fraction.
        let odd = -(a + step) * (a + b + step) * x / ((a + double_step) * (a + double_step + 1.0));
        denominator = 1.0 / avoid_zero(1.0 + odd * denominator);
        coefficient = avoid_zero(1.0 + odd / coefficient);
        let change = denominator * coefficient;
        fraction *= change;
        if (change - 1.0).abs() < tolerance {
            break;
        }
    }
    fraction
}

/// Evaluate a double precision function of an operand and a tolerance for a float of any width.
pub(super) fn evaluate_in_double<T: SpecialFloat>(
    function: impl Fn(f64, f64) -> f64,
    operand: T,
) -> T {
    T::from_double(function(operand.to_double(), T::TOLERANCE))
}

/// Evaluate a double precision function of two operands and a tolerance for floats of any width.
pub(super) fn evaluate_pair_in_double<T: SpecialFloat>(
    function: impl Fn(f64, f64, f64) -> f64,
    first: T,
    second: T,
) -> T {
    T::from_double(function(
        first.to_double(),
        second.to_double(),
        T::TOLERANCE,
    ))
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
            (DynValue::F32(a), DynValue::F32(b), DynValue::F32(x)) => Ok(DynValue::F32(
                compute_incomplete_beta(name, a, b, x)?.into(),
            )),
            (DynValue::F64(a), DynValue::F64(b), DynValue::F64(x)) => Ok(DynValue::F64(
                compute_incomplete_beta(name, a, b, x)?.into(),
            )),
            (a, _, _) => Err(create_unsupported_dtype_error(name, a)),
        }
    }
}

/// Compute the incomplete beta function for broadcast arrays of one float type.
fn compute_incomplete_beta<T: SpecialFloat>(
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
        T::from_double(regularized_incomplete_beta(
            a.to_double(),
            b.to_double(),
            x.to_double(),
            T::TOLERANCE,
        ))
    }))
}

#[cfg(test)]
mod tests {
    //! Tests for the special functions.

    use ndarray::array;
    use pyo3::Python;

    use super::{
        BESSEL_ASYMPTOTIC_START, Differentiable, Dual, RegularizedIncompleteBeta, SMALLEST_DIVISOR,
        SpecialFloat, avoid_zero, bessel_i0e, bessel_i1e, evaluate_in_double,
        evaluate_pair_in_double, igamma, igamma_grad_a, igammac, polygamma,
        regularized_incomplete_beta, zeta,
    };
    use crate::dtype::DynValue;
    use std::f64::consts::PI;

    /// Assert that two numbers have a relative difference below `tolerance`.
    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance * expected.abs(),
            "{actual} differs from {expected}"
        );
    }

    /// `evaluate_in_double` and `evaluate_pair_in_double` call the function with the tolerance of
    /// the float type, and the result has the width of the operands.
    #[test]
    fn double_precision_evaluation_keeps_the_type() {
        fn evaluate_tolerance<T: SpecialFloat>(zero: T) -> T {
            evaluate_in_double(|operand, tolerance| operand + tolerance, zero)
        }
        assert_eq!(evaluate_tolerance(0.0f32), f32::TOLERANCE as f32);
        let product: f64 = evaluate_pair_in_double(
            |first, second, tolerance| first * second + tolerance,
            0.0,
            2.0,
        );
        assert_eq!(product, f64::TOLERANCE);
    }

    /// `Dual` has the derivatives of the arithmetic operations in `Differentiable`.
    #[test]
    fn dual_arithmetic_computes_derivatives() {
        fn create_operands<T: Differentiable>() -> (T, T) {
            (T::create_parameter(3.0), T::create_constant(2.0))
        }
        let (parameter, constant) = create_operands::<Dual>();
        for (result, value, derivative) in [
            (parameter.add(constant), 5.0, 1.0),
            (constant.subtract(parameter), -1.0, -1.0),
            (parameter.multiply(parameter), 9.0, 6.0),
            (constant.divide(parameter), 2.0 / 3.0, -2.0 / 9.0),
        ] {
            assert_close(result.value(), value, 1e-15);
            assert_close(result.derivative(), derivative, 1e-15);
        }
    }

    /// The `f32` implementation of `SpecialFloat` has a tolerance that keeps the results accurate.
    #[test]
    fn single_precision_tolerance_is_accurate() {
        let functions = [igamma, igammac, igamma_grad_a, zeta];
        for (function, first, second) in functions.into_iter().flat_map(|function| {
            [
                (2.5, 0.5),
                (1.5, 3.0),
                (12.0, 9.0),
                (20.0, 60.0),
                (30.0, 45.0),
            ]
            .map(|(first, second)| (function, first, second))
        }) {
            let exact = function(first, second, f64::TOLERANCE);
            assert_close(function(first, second, f32::TOLERANCE), exact, 1e-8);
        }
    }

    /// The incomplete gamma functions have the closed forms of the shapes 1 and one half.
    #[test]
    fn incomplete_gamma_matches_closed_forms() {
        for x in [0.1, 0.9, 1.5, 4.0, 25.0] {
            assert_close(igamma(1.0, x, f64::TOLERANCE), 1.0 - (-x).exp(), 1e-13);
            assert_close(igammac(1.0, x, f64::TOLERANCE), (-x).exp(), 1e-13);
            assert_close(igamma(0.5, x, f64::TOLERANCE), libm::erf(x.sqrt()), 1e-13);
        }
    }

    /// The incomplete gamma functions are between zero and one for a very large shape.
    #[test]
    fn incomplete_gamma_stays_a_probability_for_a_large_shape() {
        for shape in [1e8, 1e15, 1e30] {
            let lower = igamma(shape, shape, f64::TOLERANCE);
            let upper = igammac(shape, shape, f64::TOLERANCE);
            assert!((0.0..=1.0).contains(&lower), "igamma gives {lower}");
            assert!((0.0..=1.0).contains(&upper), "igammac gives {upper}");
        }
    }

    /// The incomplete gamma functions return NaN or the limits outside the interior of the domain.
    #[test]
    fn incomplete_gamma_boundaries() {
        assert!(igamma(-1.0, 1.0, f64::TOLERANCE).is_nan());
        assert!(igamma(1.0, -1.0, f64::TOLERANCE).is_nan());
        assert!(igamma(f64::NAN, 1.0, f64::TOLERANCE).is_nan());
        assert!(igamma(1.0, f64::NAN, f64::TOLERANCE).is_nan());
        assert!(igamma(0.0, 0.0, f64::TOLERANCE).is_nan());
        assert_eq!(igamma(2.0, 0.0, f64::TOLERANCE), 0.0);
        assert_eq!(igammac(2.0, 0.0, f64::TOLERANCE), 1.0);
        assert_eq!(igamma(2.0, f64::INFINITY, f64::TOLERANCE), 1.0);
        assert_eq!(igammac(2.0, f64::INFINITY, f64::TOLERANCE), 0.0);
        assert_eq!(igamma(0.0, 3.0, f64::TOLERANCE), 1.0);
        assert_eq!(igammac(0.0, 3.0, f64::TOLERANCE), 0.0);
    }

    /// The derivative with respect to the shape matches a central difference.
    #[test]
    fn shape_derivative_matches_finite_difference() {
        for (a, x) in [(1.0, 2.0), (0.5, 0.3), (3.0, 10.0), (2.5, 1.0)] {
            let step = 1e-6;
            let difference = (igamma(a + step, x, f64::TOLERANCE)
                - igamma(a - step, x, f64::TOLERANCE))
                / (2.0 * step);
            assert_close(igamma_grad_a(a, x, f64::TOLERANCE), difference, 1e-6);
        }
    }

    /// A value that is nearly zero is replaced and other values are not changed.
    #[test]
    fn avoid_zero_replaces_nearly_zero_values() {
        assert_eq!(avoid_zero(0.0), SMALLEST_DIVISOR);
        assert_eq!(avoid_zero(2.0), 2.0);
    }

    /// `igamma_grad_a` returns NaN where the shape derivative is undefined and zero at `x = 0`.
    #[test]
    fn shape_derivative_boundaries() {
        assert!(igamma_grad_a(0.0, 1.0, f64::TOLERANCE).is_nan());
        assert!(igamma_grad_a(1.0, f64::INFINITY, f64::TOLERANCE).is_nan());
        assert!(igamma_grad_a(f64::INFINITY, 1.0, f64::TOLERANCE).is_nan());
        assert!(igamma_grad_a(1.0, -1.0, f64::TOLERANCE).is_nan());
        assert_eq!(igamma_grad_a(2.0, 0.0, f64::TOLERANCE), 0.0);
        assert_eq!(igamma_grad_a(f64::INFINITY, 0.0, f64::TOLERANCE), 0.0);
    }

    /// The scaled Bessel functions match their values from the literature, in the series range
    /// and the asymptotic range.
    #[test]
    fn scaled_bessel_functions_match_known_values() {
        assert_eq!(bessel_i0e(0.0, f64::TOLERANCE), 1.0);
        assert_eq!(bessel_i1e(0.0, f64::TOLERANCE), 0.0);
        assert_close(
            bessel_i0e(1.0, f64::TOLERANCE),
            0.465_759_607_593_640_4,
            1e-12,
        );
        assert_close(
            bessel_i1e(1.0, f64::TOLERANCE),
            0.207_910_415_349_708_44,
            1e-12,
        );
        assert_close(
            bessel_i0e(-1.0, f64::TOLERANCE),
            bessel_i0e(1.0, f64::TOLERANCE),
            1e-15,
        );
        assert_close(
            bessel_i1e(-1.0, f64::TOLERANCE),
            -bessel_i1e(1.0, f64::TOLERANCE),
            1e-15,
        );
        // Both ranges meet at the boundary of the series.
        let boundary = BESSEL_ASYMPTOTIC_START;
        assert_close(
            bessel_i0e(boundary + 1e-9, f64::TOLERANCE),
            bessel_i0e(boundary, f64::TOLERANCE),
            1e-9,
        );
        assert_close(
            bessel_i1e(boundary + 1e-9, f64::TOLERANCE),
            bessel_i1e(boundary, f64::TOLERANCE),
            1e-9,
        );
        assert_close(
            bessel_i0e(1e4, f64::TOLERANCE),
            1.0 / (2.0 * PI * 1e4).sqrt(),
            1e-3,
        );
    }

    /// The zeta function matches the Riemann zeta values and the Hurwitz shift relation.
    #[test]
    fn zeta_matches_known_values() {
        assert_close(zeta(2.0, 1.0, f64::TOLERANCE), PI * PI / 6.0, 1e-14);
        assert_close(zeta(4.0, 1.0, f64::TOLERANCE), PI.powi(4) / 90.0, 1e-14);
        assert_close(
            zeta(3.0, 2.5, f64::TOLERANCE),
            zeta(3.0, 1.5, f64::TOLERANCE) - 1.5_f64.powi(-3),
            1e-13,
        );
        // The sum of two terms needs the Euler-Maclaurin terms for a large `q`.
        assert_close(zeta(2.0, 1e4, f64::TOLERANCE), 1.0 / 1e4 + 0.5 / 1e8, 1e-6);
    }

    /// The zeta function has a pole at `x = 1` and is NaN or infinite at the other special cases.
    #[test]
    fn zeta_special_cases() {
        assert_eq!(zeta(1.0, 2.0, f64::TOLERANCE), f64::INFINITY);
        assert_eq!(zeta(1.0, f64::NAN, f64::TOLERANCE), f64::INFINITY);
        assert!(zeta(0.5, 2.0, f64::TOLERANCE).is_nan());
        assert!(zeta(f64::NAN, 2.0, f64::TOLERANCE).is_nan());
        assert!(zeta(2.0, f64::NAN, f64::TOLERANCE).is_nan());
        assert!(zeta(f64::INFINITY, 2.0, f64::TOLERANCE).is_nan());
        assert!(zeta(2.0, f64::INFINITY, f64::TOLERANCE).is_nan());
        assert_eq!(zeta(2.0, -3.0, f64::TOLERANCE), f64::INFINITY);
        assert_eq!(zeta(0.0, 0.0, f64::TOLERANCE), f64::INFINITY);
        assert!(zeta(3.0, -3.0, f64::TOLERANCE).is_nan());
        assert!(zeta(2.5, -1.5, f64::TOLERANCE).is_nan());
        assert_close(
            zeta(3.0, -1.5, f64::TOLERANCE),
            0.118_102_025_820_864_13,
            1e-10,
        );
    }

    /// The polygamma function matches the known values of the trigamma and the order zero case.
    #[test]
    fn polygamma_matches_known_values() {
        assert_close(polygamma(1.0, 1.0, f64::TOLERANCE), PI * PI / 6.0, 1e-14);
        assert_close(
            polygamma(2.0, 1.0, f64::TOLERANCE),
            -2.0 * 1.202_056_903_159_594_3,
            1e-13,
        );
        assert_close(
            polygamma(0.0, 1.0, f64::TOLERANCE),
            -0.577_215_664_901_532_9,
            1e-13,
        );
        assert!(polygamma(0.5, 1.0, f64::TOLERANCE).is_nan());
        assert!(polygamma(-1.0, 1.0, f64::TOLERANCE).is_nan());
        assert!(polygamma(1.0, f64::NAN, f64::TOLERANCE).is_nan());
        assert!(polygamma(f64::NAN, 1.0, f64::TOLERANCE).is_nan());
    }

    /// The incomplete beta function has closed forms for the shapes 1 and returns the limits at
    /// the boundaries of its domain.
    #[test]
    fn incomplete_beta_matches_closed_forms_and_boundaries() {
        for x in [0.1, 0.5, 0.95] {
            assert_close(
                regularized_incomplete_beta(1.0, 1.0, x, f64::TOLERANCE),
                x,
                1e-13,
            );
            assert_close(
                regularized_incomplete_beta(2.0, 1.0, x, f64::TOLERANCE),
                x * x,
                1e-13,
            );
            assert_close(
                regularized_incomplete_beta(1.0, 2.0, x, f64::TOLERANCE),
                1.0 - (1.0 - x).powi(2),
                1e-13,
            );
        }
        // The symmetry relation is used above the mean of the distribution.
        assert_close(
            regularized_incomplete_beta(3.0, 5.0, 0.9, f64::TOLERANCE),
            1.0 - regularized_incomplete_beta(5.0, 3.0, 0.1, f64::TOLERANCE),
            1e-13,
        );
        assert_eq!(
            regularized_incomplete_beta(2.0, 3.0, 0.0, f64::TOLERANCE),
            0.0
        );
        assert_eq!(
            regularized_incomplete_beta(2.0, 3.0, 1.0, f64::TOLERANCE),
            1.0
        );
        assert_eq!(
            regularized_incomplete_beta(0.0, 3.0, 0.5, f64::TOLERANCE),
            1.0
        );
        assert_eq!(
            regularized_incomplete_beta(2.0, f64::INFINITY, 0.5, f64::TOLERANCE),
            1.0
        );
        assert_eq!(
            regularized_incomplete_beta(2.0, 0.0, 0.5, f64::TOLERANCE),
            0.0
        );
        assert_eq!(
            regularized_incomplete_beta(f64::INFINITY, 3.0, 0.5, f64::TOLERANCE),
            0.0
        );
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
            assert!(regularized_incomplete_beta(a, b, x, f64::TOLERANCE).is_nan());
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
