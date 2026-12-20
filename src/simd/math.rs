//! Contains the elementwise math functions in a form that the compiler vectorizes.
//!
//! The functions in this module are polynomial approximations. Each function has no branch that
//! skips work, so the loops in `super` can compile it to vector instructions. Exceptional inputs,
//! such as infinities and NaN, are handled by comparisons that select a value. The results
//! differ from the C library by a few units in the last place.
//!
//! The trigonometric functions are accurate only for arguments up to a limit. Arguments beyond
//! the limit need the C library, see `VectorizableFloat::is_outside_trigonometric_range`.

// A negated comparison is true for NaN, so the code uses it on purpose.
#![allow(clippy::neg_cmp_op_on_partial_ord)]
// The constants contain more digits than the type stores, so that they match the published
// values of the algorithms.
#![allow(clippy::excessive_precision)]

/// Elementwise math functions for a floating point type, in a form that the compiler vectorizes.
pub trait VectorizableFloat: Copy {
    /// Return `e` to the power of `self`.
    fn vectorizable_exp(self) -> Self;

    /// Return 2 to the power of `self`.
    fn vectorizable_exp2(self) -> Self;

    /// Return `e` to the power of `self`, minus one. The result is accurate for small `self`.
    fn vectorizable_exp_m1(self) -> Self;

    /// Return the natural logarithm of `self`.
    fn vectorizable_ln(self) -> Self;

    /// Return the natural logarithm of one plus `self`. The result is accurate for small `self`.
    fn vectorizable_ln_1p(self) -> Self;

    /// Return the hyperbolic tangent of `self`.
    fn vectorizable_tanh(self) -> Self;

    /// Return the logistic function `1 / (1 + e^-self)`.
    fn vectorizable_logistic(self) -> Self;

    /// Return `true` if the sine, cosine and tangent of `self` are not accurate, because `self`
    /// is large, infinite or NaN. The result of these functions is not defined for such an
    /// argument, and the caller must use the C library.
    fn is_outside_trigonometric_range(self) -> bool;

    /// Return the sine of `self`, if `is_outside_trigonometric_range` is `false`.
    fn vectorizable_sin(self) -> Self;

    /// Return the cosine of `self`, if `is_outside_trigonometric_range` is `false`.
    fn vectorizable_cos(self) -> Self;

    /// Return the tangent of `self`, if `is_outside_trigonometric_range` is `false`.
    fn vectorizable_tan(self) -> Self;
}

/// Evaluate a polynomial with Horner's method. The coefficients start with the highest degree.
macro_rules! define_horner {
    ($name:ident, $type:ty) => {
        #[inline(always)]
        fn $name<const COEFFICIENT_COUNT: usize>(
            x: $type,
            coefficients: [$type; COEFFICIENT_COUNT],
        ) -> $type {
            let mut result = coefficients[0];
            // The loop has a constant length, so the compiler unrolls it.
            for coefficient in &coefficients[1..] {
                result = result * x + coefficient;
            }
            result
        }
    };
}

define_horner!(horner_f32, f32);
define_horner!(horner_f64, f64);

// The functions for `f32` and `f64` have the same structure. The comments are in the `f32`
// versions and the `f64` versions only describe how they differ.

/// Add this to a `f32` of small magnitude to round it to an integer in the low bits of the
/// mantissa. The constant is `1.5 * 2^23`. The sum has the integer in the low mantissa bits. The
/// code reads these bits because the compiler cannot vectorize a cast from float to integer.
const F32_ROUNDING_CONSTANT: f32 = 12_582_912.0;

/// The bit pattern of `F32_ROUNDING_CONSTANT`, which the integer is added to.
const F32_ROUNDING_BITS: u32 = 0x4B40_0000;

/// Return `x` rounded to the nearest integer, as a float and as an integer. The magnitude of `x`
/// must be less than `2^22`.
#[inline(always)]
fn round_f32(x: f32) -> (f32, i32) {
    let shifted = x + F32_ROUNDING_CONSTANT;
    let integer = shifted.to_bits().wrapping_sub(F32_ROUNDING_BITS) as i32;
    (shifted - F32_ROUNDING_CONSTANT, integer)
}

/// Return the `f32` `2^exponent` for an exponent from -126 to 127.
#[inline(always)]
fn compute_power_of_two_f32(exponent: i32) -> f32 {
    f32::from_bits(((exponent + 127) << 23) as u32)
}

/// Return `value * 2^exponent`. The exponent is in the interval from -150 to 150, which is beyond
/// the range of `compute_power_of_two_f32`. The scaling is therefore applied in two halves.
#[inline(always)]
fn scale_f32(value: f32, exponent: i32) -> f32 {
    let first_half = exponent >> 1;
    value * compute_power_of_two_f32(first_half) * compute_power_of_two_f32(exponent - first_half)
}

/// Limit `x` to the interval from `lower` to `upper`. A comparison is used instead of `clamp`,
/// because a comparison leaves NaN unchanged, and a NaN result is correct.
#[inline(always)]
fn clamp_f32(x: f32, lower: f32, upper: f32) -> f32 {
    if x < lower {
        lower
    } else if x > upper {
        upper
    } else {
        x
    }
}

/// The Taylor coefficients of `(exp(r) - 1 - r) / r^2` up to `r^7`, from the highest degree. The
/// omitted terms are below `5e-9` for `|r| <= ln(2) / 2`.
const F32_EXP_COEFFICIENTS: [f32; 6] = [
    1.0 / 5_040.0,
    1.0 / 720.0,
    1.0 / 120.0,
    1.0 / 24.0,
    1.0 / 6.0,
    0.5,
];

/// Return `(q, n)` with `exp(x) = (1 + q) * 2^n`, and `q` a polynomial in `x - n * ln(2)`.
#[inline(always)]
fn compute_exp_parts_f32(x: f32) -> (f32, i32) {
    // These limits are outside the range of `f32` results.
    let x_limited = clamp_f32(x, -104.0, 89.0);
    let (n, n_integer) = round_f32(x_limited * std::f32::consts::LOG2_E);
    // `ln(2)` is the sum of a part with few bits, so that `n * LN2_HIGH` is exact, and a remainder.
    let r = x_limited - n * 0.693_359_375 + n * 2.121_944_4e-4;
    let q = r + r * r * horner_f32(r, F32_EXP_COEFFICIENTS);
    (q, n_integer)
}

#[inline(always)]
fn exp_f32(x: f32) -> f32 {
    let (q, n) = compute_exp_parts_f32(x);
    scale_f32(1.0 + q, n)
}

#[inline(always)]
fn exp2_f32(x: f32) -> f32 {
    let x_limited = clamp_f32(x, -150.0, 128.0);
    let (n, n_integer) = round_f32(x_limited);
    let r = (x_limited - n) * std::f32::consts::LN_2;
    let q = r + r * r * horner_f32(r, F32_EXP_COEFFICIENTS);
    scale_f32(1.0 + q, n_integer)
}

/// The Taylor coefficients of `(exp(x) - 1 - x) / x^2`, from the highest degree. The series is
/// accurate for `|x| <= 0.5`.
const F32_EXP_M1_COEFFICIENTS: [f32; 8] = [
    1.0 / 362_880.0,
    1.0 / 40_320.0,
    1.0 / 5_040.0,
    1.0 / 720.0,
    1.0 / 120.0,
    1.0 / 24.0,
    1.0 / 6.0,
    0.5,
];

#[inline(always)]
fn exp_m1_f32(x: f32) -> f32 {
    let (q, n) = compute_exp_parts_f32(x);
    // For a small `x`, the subtraction of 1 below cancels, so the series is used instead.
    if x.abs() < 0.5 {
        // The two negations return a negative zero for a negative zero.
        -(-x - x * x * horner_f32(x, F32_EXP_M1_COEFFICIENTS))
    } else {
        scale_f32(1.0 + q, n) - 1.0
    }
}

#[inline(always)]
fn ln_f32(x: f32) -> f32 {
    // A denormal number is scaled by `2^23`, so that its exponent field is not zero.
    let is_denormal = x < f32::MIN_POSITIVE;
    let scaled = if is_denormal { x * 8_388_608.0 } else { x };
    let bits = scaled.to_bits();
    let exponent = ((bits >> 23) & 0xFF) as i32 - 126 - if is_denormal { 23 } else { 0 };
    // The mantissa `m` is in the interval from 0.5 to 1.
    let mantissa = f32::from_bits((bits & 0x007F_FFFF) | 0x3F00_0000);
    // The interval from `sqrt(0.5)` to `sqrt(2)` is centered on 1, so that `ln(m)` is small.
    let below_center = mantissa < std::f32::consts::FRAC_1_SQRT_2;
    let exponent_float = (if below_center { exponent - 1 } else { exponent }) as f32;
    let m = if below_center {
        mantissa + mantissa - 1.0
    } else {
        mantissa - 1.0
    };
    let z = m * m;
    let polynomial = horner_f32(
        m,
        [
            7.037_683_6e-2,
            -1.151_461e-1,
            1.167_699_9e-1,
            -1.242_014_1e-1,
            1.424_932_3e-1,
            -1.666_805_8e-1,
            2.000_071_5e-1,
            -2.499_999_4e-1,
            3.333_333_1e-1,
        ],
    );
    let mut result = m * z * polynomial;
    result += exponent_float * -2.121_944_4e-4;
    result -= 0.5 * z;
    result += m;
    result += exponent_float * 0.693_359_375;
    // Exceptional arguments. A negative number and NaN have the result NaN, because the
    // comparison `x >= 0.0` is false for them.
    if !(x >= 0.0) {
        f32::NAN
    } else if x == 0.0 {
        f32::NEG_INFINITY
    } else if x == f32::INFINITY {
        f32::INFINITY
    } else {
        result
    }
}

#[inline(always)]
fn ln_1p_f32(x: f32) -> f32 {
    let sum = 1.0 + x;
    let logarithm = ln_f32(sum);
    // The correction `x / (sum - 1)` restores the digits of `x` that the addition lost.
    if sum == 1.0 {
        x
    } else if sum == f32::INFINITY {
        logarithm
    } else {
        logarithm * (x / (sum - 1.0))
    }
}

#[inline(always)]
fn tanh_f32(x: f32) -> f32 {
    // `tanh(x)` is 1 in `f32` for `x` beyond 10, and the limit keeps the exponential finite.
    let magnitude = clamp_f32(x.abs(), 0.0, 10.0);
    let exponential = exp_m1_f32(2.0 * magnitude);
    let result = exponential / (exponential + 2.0);
    if x.is_sign_negative() {
        -result
    } else {
        result
    }
}

#[inline(always)]
fn logistic_f32(x: f32) -> f32 {
    1.0 / (1.0 + exp_f32(-x))
}

/// The sine and the cosine are accurate to about 1 unit in the last place up to this magnitude. The
/// reduction of the argument is exact up to `2^15 * pi / 2`.
const F32_TRIGONOMETRIC_LIMIT: f32 = 8_192.0;

/// Return `(r, k)` with `x = k * pi / 2 + r` and `|r| <= pi / 4`.
#[inline(always)]
fn reduce_quadrant_f32(x: f32) -> (f32, i32) {
    let (k_float, k) = round_f32(x * std::f32::consts::FRAC_2_PI);
    // `pi / 2` is the sum of four parts. The first three have 11 bits, so that the products with
    // `k` are exact for `|k| < 2^13`. The fourth part is the remainder.
    let r = (((x - k_float * 1.570_312_5) - k_float * 4.837_512_969_970_703e-4)
        - k_float * 7.549_533_620_476_723e-8)
        - k_float * 2.563_344_068_257_09e-12;
    (r, k)
}

/// Return the sine of `x`, for `x = (quadrant * pi / 2) + r`.
#[inline(always)]
fn compute_sin_in_quadrant_f32(r: f32, quadrant: i32) -> f32 {
    let z = r * r;
    // The sine of a zero is the zero, with the same sign.
    let sine = if r == 0.0 {
        r
    } else {
        r + r * z * horner_f32(z, [-1.951_529_6e-4, 8.332_161e-3, -1.666_665_5e-1])
    };
    let cosine =
        1.0 - 0.5 * z + z * z * horner_f32(z, [2.443_315_7e-5, -1.388_731_6e-3, 4.166_664_6e-2]);
    let value = if quadrant & 1 == 0 { sine } else { cosine };
    if quadrant & 2 == 0 { value } else { -value }
}

#[inline(always)]
fn sin_f32(x: f32) -> f32 {
    let (r, k) = reduce_quadrant_f32(x);
    compute_sin_in_quadrant_f32(r, k)
}

#[inline(always)]
fn cos_f32(x: f32) -> f32 {
    let (r, k) = reduce_quadrant_f32(x);
    // The cosine is the sine one quadrant later.
    compute_sin_in_quadrant_f32(r, k + 1)
}

#[inline(always)]
fn tan_f32(x: f32) -> f32 {
    let (r, k) = reduce_quadrant_f32(x);
    let sine = compute_sin_in_quadrant_f32(r, 0);
    let cosine = compute_sin_in_quadrant_f32(r, 1);
    // In an odd quadrant the tangent is the negative cotangent of `r`.
    if k & 1 == 0 {
        sine / cosine
    } else {
        -cosine / sine
    }
}

impl VectorizableFloat for f32 {
    #[inline(always)]
    fn vectorizable_exp(self) -> f32 {
        exp_f32(self)
    }

    #[inline(always)]
    fn vectorizable_exp2(self) -> f32 {
        exp2_f32(self)
    }

    #[inline(always)]
    fn vectorizable_exp_m1(self) -> f32 {
        exp_m1_f32(self)
    }

    #[inline(always)]
    fn vectorizable_ln(self) -> f32 {
        ln_f32(self)
    }

    #[inline(always)]
    fn vectorizable_ln_1p(self) -> f32 {
        ln_1p_f32(self)
    }

    #[inline(always)]
    fn vectorizable_tanh(self) -> f32 {
        tanh_f32(self)
    }

    #[inline(always)]
    fn vectorizable_logistic(self) -> f32 {
        logistic_f32(self)
    }

    #[inline(always)]
    fn is_outside_trigonometric_range(self) -> bool {
        // The comparison is false for NaN, so the negation includes NaN.
        !(self.abs() <= F32_TRIGONOMETRIC_LIMIT)
    }

    #[inline(always)]
    fn vectorizable_sin(self) -> f32 {
        sin_f32(self)
    }

    #[inline(always)]
    fn vectorizable_cos(self) -> f32 {
        cos_f32(self)
    }

    #[inline(always)]
    fn vectorizable_tan(self) -> f32 {
        tan_f32(self)
    }
}

/// Add this to a `f64` of small magnitude to round it to an integer in the low bits of the
/// mantissa. The constant is `1.5 * 2^52`.
const F64_ROUNDING_CONSTANT: f64 = 6_755_399_441_055_744.0;

/// The bit pattern of `F64_ROUNDING_CONSTANT`.
const F64_ROUNDING_BITS: u64 = 0x4338_0000_0000_0000;

#[inline(always)]
fn round_f64(x: f64) -> (f64, i64) {
    let shifted = x + F64_ROUNDING_CONSTANT;
    let integer = shifted.to_bits().wrapping_sub(F64_ROUNDING_BITS) as i64;
    (shifted - F64_ROUNDING_CONSTANT, integer)
}

/// Return the `f64` `2^exponent` for an exponent from -1022 to 1023.
#[inline(always)]
fn compute_power_of_two_f64(exponent: i64) -> f64 {
    f64::from_bits(((exponent + 1023) << 52) as u64)
}

#[inline(always)]
fn scale_f64(value: f64, exponent: i64) -> f64 {
    let first_half = exponent >> 1;
    value * compute_power_of_two_f64(first_half) * compute_power_of_two_f64(exponent - first_half)
}

#[inline(always)]
fn clamp_f64(x: f64, lower: f64, upper: f64) -> f64 {
    if x < lower {
        lower
    } else if x > upper {
        upper
    } else {
        x
    }
}

/// The Taylor coefficients of `(exp(r) - 1 - r) / r^2`, from the highest degree.
const F64_EXP_COEFFICIENTS: [f64; 12] = [
    1.0 / 6_227_020_800.0,
    1.0 / 479_001_600.0,
    1.0 / 39_916_800.0,
    1.0 / 3_628_800.0,
    1.0 / 362_880.0,
    1.0 / 40_320.0,
    1.0 / 5_040.0,
    1.0 / 720.0,
    1.0 / 120.0,
    1.0 / 24.0,
    1.0 / 6.0,
    0.5,
];

/// Return `exp(r) - 1` for `|r| <= 0.35`.
#[inline(always)]
fn evaluate_exp_m1_polynomial_f64(r: f64) -> f64 {
    r + r * r * horner_f64(r, F64_EXP_COEFFICIENTS)
}

#[inline(always)]
fn compute_exp_parts_f64(x: f64) -> (f64, i64) {
    let x_limited = clamp_f64(x, -746.0, 710.0);
    let (n, n_integer) = round_f64(x_limited * std::f64::consts::LOG2_E);
    let r = x_limited - n * 6.931_457_519_531_25e-1 - n * 1.428_606_820_309_417_2e-6;
    (evaluate_exp_m1_polynomial_f64(r), n_integer)
}

#[inline(always)]
fn exp_f64(x: f64) -> f64 {
    let (q, n) = compute_exp_parts_f64(x);
    scale_f64(1.0 + q, n)
}

#[inline(always)]
fn exp2_f64(x: f64) -> f64 {
    let x_limited = clamp_f64(x, -1080.0, 1025.0);
    let (n, n_integer) = round_f64(x_limited);
    let r = (x_limited - n) * std::f64::consts::LN_2;
    scale_f64(1.0 + evaluate_exp_m1_polynomial_f64(r), n_integer)
}

/// The Taylor coefficients of `(exp(x) - 1 - x) / x^2`, from the highest degree. The series is
/// accurate for `|x| <= 0.5`.
const F64_EXP_M1_COEFFICIENTS: [f64; 16] = [
    1.0 / 355_687_428_096_000.0,
    1.0 / 20_922_789_888_000.0,
    1.0 / 1_307_674_368_000.0,
    1.0 / 87_178_291_200.0,
    1.0 / 6_227_020_800.0,
    1.0 / 479_001_600.0,
    1.0 / 39_916_800.0,
    1.0 / 3_628_800.0,
    1.0 / 362_880.0,
    1.0 / 40_320.0,
    1.0 / 5_040.0,
    1.0 / 720.0,
    1.0 / 120.0,
    1.0 / 24.0,
    1.0 / 6.0,
    0.5,
];

#[inline(always)]
fn exp_m1_f64(x: f64) -> f64 {
    let (q, n) = compute_exp_parts_f64(x);
    if x.abs() < 0.5 {
        // The two negations return a negative zero for a negative zero.
        -(-x - x * x * horner_f64(x, F64_EXP_M1_COEFFICIENTS))
    } else {
        scale_f64(1.0 + q, n) - 1.0
    }
}

#[inline(always)]
fn ln_f64(x: f64) -> f64 {
    let is_denormal = x < f64::MIN_POSITIVE;
    let scaled = if is_denormal {
        x * 4_503_599_627_370_496.0
    } else {
        x
    };
    let bits = scaled.to_bits();
    let exponent = ((bits >> 52) & 0x7FF) as i64 - 1022 - if is_denormal { 52 } else { 0 };
    let mantissa = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FE0_0000_0000_0000);
    let below_center = mantissa < std::f64::consts::FRAC_1_SQRT_2;
    let exponent_float = (if below_center { exponent - 1 } else { exponent }) as f64;
    let m = if below_center {
        mantissa + mantissa
    } else {
        mantissa
    };
    // `ln(m) = 2 * atanh(s)` with `s = (m - 1) / (m + 1)`, and `|s| <= 0.172`.
    let s = (m - 1.0) / (m + 1.0);
    let z = s * s;
    let polynomial = horner_f64(
        z,
        [
            1.0 / 23.0,
            1.0 / 21.0,
            1.0 / 19.0,
            1.0 / 17.0,
            1.0 / 15.0,
            1.0 / 13.0,
            1.0 / 11.0,
            1.0 / 9.0,
            1.0 / 7.0,
            1.0 / 5.0,
            1.0 / 3.0,
            1.0,
        ],
    );
    let result = exponent_float * 6.931_471_803_691_238e-1
        + (exponent_float * 1.908_214_929_270_587_7e-10 + 2.0 * s * polynomial);
    if !(x >= 0.0) {
        f64::NAN
    } else if x == 0.0 {
        f64::NEG_INFINITY
    } else if x == f64::INFINITY {
        f64::INFINITY
    } else {
        result
    }
}

#[inline(always)]
fn ln_1p_f64(x: f64) -> f64 {
    let sum = 1.0 + x;
    let logarithm = ln_f64(sum);
    if sum == 1.0 {
        x
    } else if sum == f64::INFINITY {
        logarithm
    } else {
        logarithm * (x / (sum - 1.0))
    }
}

#[inline(always)]
fn tanh_f64(x: f64) -> f64 {
    let magnitude = clamp_f64(x.abs(), 0.0, 20.0);
    let exponential = exp_m1_f64(2.0 * magnitude);
    let result = exponential / (exponential + 2.0);
    if x.is_sign_negative() {
        -result
    } else {
        result
    }
}

#[inline(always)]
fn logistic_f64(x: f64) -> f64 {
    1.0 / (1.0 + exp_f64(-x))
}

/// The reduction of the argument is exact up to this magnitude, see `F32_TRIGONOMETRIC_LIMIT`.
const F64_TRIGONOMETRIC_LIMIT: f64 = 1_048_576.0;

#[inline(always)]
fn reduce_quadrant_f64(x: f64) -> (f64, i64) {
    let (k_float, k) = round_f64(x * std::f64::consts::FRAC_2_PI);
    // The first three parts have 33 bits, so that the products with `k` are exact for
    // `|k| < 2^20`.
    let r = (((x - k_float * 1.570_796_326_734_125_6) - k_float * 6.077_100_506_303_966e-11)
        - k_float * 2.022_266_248_711_166_5e-21)
        - k_float * 8.478_427_660_368_899e-32;
    (r, k)
}

#[inline(always)]
fn compute_sin_in_quadrant_f64(r: f64, quadrant: i64) -> f64 {
    let z = r * r;
    // The Taylor series of the sine up to `r^17` and of the cosine up to `r^18`.
    // The sine of a zero is the zero, with the same sign.
    let sine = if r == 0.0 {
        r
    } else {
        r + r
            * z
            * horner_f64(
                z,
                [
                    1.0 / 355_687_428_096_000.0,
                    -1.0 / 1_307_674_368_000.0,
                    1.0 / 6_227_020_800.0,
                    -1.0 / 39_916_800.0,
                    1.0 / 362_880.0,
                    -1.0 / 5_040.0,
                    1.0 / 120.0,
                    -1.0 / 6.0,
                ],
            )
    };
    let cosine = 1.0 - 0.5 * z
        + z * z
            * horner_f64(
                z,
                [
                    -1.0 / 6_402_373_705_728_000.0,
                    1.0 / 20_922_789_888_000.0,
                    -1.0 / 87_178_291_200.0,
                    1.0 / 479_001_600.0,
                    -1.0 / 3_628_800.0,
                    1.0 / 40_320.0,
                    -1.0 / 720.0,
                    1.0 / 24.0,
                ],
            );
    let value = if quadrant & 1 == 0 { sine } else { cosine };
    if quadrant & 2 == 0 { value } else { -value }
}

#[inline(always)]
fn sin_f64(x: f64) -> f64 {
    let (r, k) = reduce_quadrant_f64(x);
    compute_sin_in_quadrant_f64(r, k)
}

#[inline(always)]
fn cos_f64(x: f64) -> f64 {
    let (r, k) = reduce_quadrant_f64(x);
    compute_sin_in_quadrant_f64(r, k + 1)
}

#[inline(always)]
fn tan_f64(x: f64) -> f64 {
    let (r, k) = reduce_quadrant_f64(x);
    let sine = compute_sin_in_quadrant_f64(r, 0);
    let cosine = compute_sin_in_quadrant_f64(r, 1);
    if k & 1 == 0 {
        sine / cosine
    } else {
        -cosine / sine
    }
}

impl VectorizableFloat for f64 {
    #[inline(always)]
    fn vectorizable_exp(self) -> f64 {
        exp_f64(self)
    }

    #[inline(always)]
    fn vectorizable_exp2(self) -> f64 {
        exp2_f64(self)
    }

    #[inline(always)]
    fn vectorizable_exp_m1(self) -> f64 {
        exp_m1_f64(self)
    }

    #[inline(always)]
    fn vectorizable_ln(self) -> f64 {
        ln_f64(self)
    }

    #[inline(always)]
    fn vectorizable_ln_1p(self) -> f64 {
        ln_1p_f64(self)
    }

    #[inline(always)]
    fn vectorizable_tanh(self) -> f64 {
        tanh_f64(self)
    }

    #[inline(always)]
    fn vectorizable_logistic(self) -> f64 {
        logistic_f64(self)
    }

    #[inline(always)]
    fn is_outside_trigonometric_range(self) -> bool {
        !(self.abs() <= F64_TRIGONOMETRIC_LIMIT)
    }

    #[inline(always)]
    fn vectorizable_sin(self) -> f64 {
        sin_f64(self)
    }

    #[inline(always)]
    fn vectorizable_cos(self) -> f64 {
        cos_f64(self)
    }

    #[inline(always)]
    fn vectorizable_tan(self) -> f64 {
        tan_f64(self)
    }
}

#[cfg(test)]
mod tests {
    //! Tests for the vectorized math functions.

    use super::{F32_TRIGONOMETRIC_LIMIT, F64_TRIGONOMETRIC_LIMIT, VectorizableFloat};

    /// `VectorizableFloat` is a bound for generic code, which calls the functions of both float
    /// types in the same way.
    #[test]
    fn vectorizable_float_is_usable_as_a_generic_bound() {
        fn exponential_of_logarithm<T: VectorizableFloat>(value: T) -> T {
            value.vectorizable_ln().vectorizable_exp()
        }
        assert!((exponential_of_logarithm(2.5f32) - 2.5).abs() < 1e-5);
        assert!((exponential_of_logarithm(2.5f64) - 2.5).abs() < 1e-12);
    }

    /// The `vectorizable_exp_m1` function returns a zero with the sign of its argument.
    #[test]
    fn expm1_keeps_the_sign_of_zero() {
        for zero in [0.0f32, -0.0] {
            assert_eq!(zero.vectorizable_exp_m1().to_bits(), zero.to_bits());
        }
        for zero in [0.0f64, -0.0] {
            assert_eq!(zero.vectorizable_exp_m1().to_bits(), zero.to_bits());
        }
    }

    /// Return the distance between `actual` and `expected` in units in the last place. Two NaN
    /// values have the distance 0.
    fn distance_in_ulps_f32(actual: f32, expected: f32) -> f32 {
        if actual.is_nan() && expected.is_nan() || actual == expected {
            return 0.0;
        }
        let spacing = f32::from_bits(expected.abs().to_bits() + 1) - expected.abs();
        (actual - expected).abs() / spacing
    }

    fn distance_in_ulps_f64(actual: f64, expected: f64) -> f64 {
        if actual.is_nan() && expected.is_nan() || actual == expected {
            return 0.0;
        }
        let spacing = f64::from_bits(expected.abs().to_bits() + 1) - expected.abs();
        (actual - expected).abs() / spacing
    }

    /// Compare a function with its reference at `count` points from `start` to `end`. Return the
    /// largest distance in units in the last place, with its argument.
    fn worst_error_f32(
        start: f32,
        end: f32,
        count: u32,
        function: impl Fn(f32) -> f32,
        reference: impl Fn(f32) -> f32,
    ) -> (f32, f32) {
        let mut worst = (0.0, start);
        for index in 0..count {
            let x = start + (end - start) * index as f32 / count as f32;
            let error = distance_in_ulps_f32(function(x), reference(x));
            if error > worst.0 {
                worst = (error, x);
            }
        }
        worst
    }

    fn worst_error_f64(
        start: f64,
        end: f64,
        count: u32,
        function: impl Fn(f64) -> f64,
        reference: impl Fn(f64) -> f64,
    ) -> (f64, f64) {
        let mut worst = (0.0, start);
        for index in 0..count {
            let x = start + (end - start) * index as f64 / count as f64;
            let error = distance_in_ulps_f64(function(x), reference(x));
            if error > worst.0 {
                worst = (error, x);
            }
        }
        worst
    }

    /// Assert that the worst error is below `limit` units in the last place.
    macro_rules! assert_accurate {
        ($worst:expr, $limit:expr) => {
            let (error, argument) = $worst;
            assert!(error < $limit, "error {error} ulp at {argument:e}");
        };
    }

    /// The vectorized exponential functions match the library functions for `f32`.
    #[test]
    fn exponentials_match_the_library_f32() {
        assert_accurate!(
            worst_error_f32(-105.0, 90.0, 400_000, f32::vectorizable_exp, f32::exp),
            5.0
        );
        assert_accurate!(
            worst_error_f32(-150.0, 129.0, 400_000, f32::vectorizable_exp2, f32::exp2),
            5.0
        );
        assert_accurate!(
            worst_error_f32(-30.0, 90.0, 400_000, f32::vectorizable_exp_m1, f32::exp_m1),
            5.0
        );
        assert_accurate!(
            worst_error_f32(-1.0, 1.0, 400_000, f32::vectorizable_exp_m1, f32::exp_m1),
            5.0
        );
        assert_accurate!(
            worst_error_f32(-1e-3, 1e-3, 40_000, f32::vectorizable_exp_m1, f32::exp_m1),
            5.0
        );
    }

    /// The vectorized exponential functions match the library functions for `f64`.
    #[test]
    fn exponentials_match_the_library_f64() {
        assert_accurate!(
            worst_error_f64(-750.0, 710.0, 400_000, f64::vectorizable_exp, f64::exp),
            5.0
        );
        assert_accurate!(
            worst_error_f64(-1080.0, 1025.0, 400_000, f64::vectorizable_exp2, f64::exp2),
            5.0
        );
        assert_accurate!(
            worst_error_f64(-40.0, 710.0, 400_000, f64::vectorizable_exp_m1, f64::exp_m1),
            5.0
        );
        assert_accurate!(
            worst_error_f64(-1.0, 1.0, 400_000, f64::vectorizable_exp_m1, f64::exp_m1),
            5.0
        );
        assert_accurate!(
            worst_error_f64(-1e-6, 1e-6, 40_000, f64::vectorizable_exp_m1, f64::exp_m1),
            5.0
        );
    }

    /// The vectorized logarithm functions match the library functions for `f32`.
    #[test]
    fn logarithms_match_the_library_f32() {
        assert_accurate!(
            worst_error_f32(1e-3, 100.0, 400_000, f32::vectorizable_ln, f32::ln),
            5.0
        );
        assert_accurate!(
            worst_error_f32(0.9, 1.1, 400_000, f32::vectorizable_ln, f32::ln),
            5.0
        );
        assert_accurate!(
            worst_error_f32(1e-45, 1e-37, 400_000, f32::vectorizable_ln, f32::ln),
            5.0
        );
        assert_accurate!(
            worst_error_f32(1e30, 3.4e38, 40_000, f32::vectorizable_ln, f32::ln),
            5.0
        );
        assert_accurate!(
            worst_error_f32(-0.99, 100.0, 400_000, f32::vectorizable_ln_1p, f32::ln_1p),
            5.0
        );
        assert_accurate!(
            worst_error_f32(-1e-4, 1e-4, 40_000, f32::vectorizable_ln_1p, f32::ln_1p),
            5.0
        );
    }

    /// The vectorized logarithm functions match the library functions for `f64`.
    #[test]
    fn logarithms_match_the_library_f64() {
        assert_accurate!(
            worst_error_f64(1e-3, 100.0, 400_000, f64::vectorizable_ln, f64::ln),
            5.0
        );
        assert_accurate!(
            worst_error_f64(0.9, 1.1, 400_000, f64::vectorizable_ln, f64::ln),
            5.0
        );
        assert_accurate!(
            worst_error_f64(1e-320, 1e-300, 400_000, f64::vectorizable_ln, f64::ln),
            5.0
        );
        assert_accurate!(
            worst_error_f64(1e300, 1.7e308, 40_000, f64::vectorizable_ln, f64::ln),
            5.0
        );
        assert_accurate!(
            worst_error_f64(-0.99, 100.0, 400_000, f64::vectorizable_ln_1p, f64::ln_1p),
            5.0
        );
        assert_accurate!(
            worst_error_f64(-1e-8, 1e-8, 40_000, f64::vectorizable_ln_1p, f64::ln_1p),
            5.0
        );
    }

    /// The vectorized hyperbolic functions match the library functions.
    #[test]
    fn hyperbolic_functions_match_the_library() {
        assert_accurate!(
            worst_error_f32(-12.0, 12.0, 400_000, f32::vectorizable_tanh, f32::tanh),
            5.0
        );
        assert_accurate!(
            worst_error_f32(-1e-3, 1e-3, 40_000, f32::vectorizable_tanh, f32::tanh),
            5.0
        );
        assert_accurate!(
            worst_error_f64(-25.0, 25.0, 400_000, f64::vectorizable_tanh, f64::tanh),
            5.0
        );
        assert_accurate!(
            worst_error_f64(-1e-6, 1e-6, 40_000, f64::vectorizable_tanh, f64::tanh),
            5.0
        );
        let logistic_f32 = |x: f32| 1.0 / (1.0 + (-x).exp());
        assert_accurate!(
            worst_error_f32(
                -110.0,
                110.0,
                400_000,
                f32::vectorizable_logistic,
                logistic_f32
            ),
            5.0
        );
        let logistic_f64 = |x: f64| 1.0 / (1.0 + (-x).exp());
        assert_accurate!(
            worst_error_f64(
                -750.0,
                750.0,
                400_000,
                f64::vectorizable_logistic,
                logistic_f64
            ),
            5.0
        );
    }

    /// The vectorized trigonometric functions match the library functions for `f32`.
    #[test]
    fn trigonometric_functions_match_the_library_f32() {
        let limit = F32_TRIGONOMETRIC_LIMIT;
        assert_accurate!(
            worst_error_f32(-limit, limit, 800_000, f32::vectorizable_sin, f32::sin),
            5.0
        );
        assert_accurate!(
            worst_error_f32(-limit, limit, 800_000, f32::vectorizable_cos, f32::cos),
            5.0
        );
        assert_accurate!(
            worst_error_f32(-limit, limit, 800_000, f32::vectorizable_tan, f32::tan),
            6.0
        );
        assert_accurate!(
            worst_error_f32(-1e-3, 1e-3, 40_000, f32::vectorizable_sin, f32::sin),
            2.0
        );
    }

    /// The vectorized trigonometric functions match the library functions for `f64`.
    #[test]
    fn trigonometric_functions_match_the_library_f64() {
        let limit = F64_TRIGONOMETRIC_LIMIT;
        assert_accurate!(
            worst_error_f64(-limit, limit, 800_000, f64::vectorizable_sin, f64::sin),
            5.0
        );
        assert_accurate!(
            worst_error_f64(-limit, limit, 800_000, f64::vectorizable_cos, f64::cos),
            5.0
        );
        assert_accurate!(
            worst_error_f64(-limit, limit, 800_000, f64::vectorizable_tan, f64::tan),
            6.0
        );
        assert_accurate!(
            worst_error_f64(-1e-6, 1e-6, 40_000, f64::vectorizable_sin, f64::sin),
            2.0
        );
    }

    /// Check the results for infinities, NaN, zeros and arguments at the ends of the range.
    macro_rules! check_exceptional_values {
        ($type:ty, $test_name:ident) => {
            #[test]
            fn $test_name() {
                let infinity = <$type>::INFINITY;
                let nan = <$type>::NAN;
                assert_eq!(infinity.vectorizable_exp(), infinity);
                assert_eq!((-infinity).vectorizable_exp(), 0.0);
                assert!(nan.vectorizable_exp().is_nan());
                assert_eq!(infinity.vectorizable_exp2(), infinity);
                assert_eq!((-infinity).vectorizable_exp2(), 0.0);
                assert!(nan.vectorizable_exp2().is_nan());
                assert_eq!(infinity.vectorizable_exp_m1(), infinity);
                assert_eq!((-infinity).vectorizable_exp_m1(), -1.0);
                assert!(nan.vectorizable_exp_m1().is_nan());
                assert_eq!(infinity.vectorizable_ln(), infinity);
                assert_eq!((0.0 as $type).vectorizable_ln(), <$type>::NEG_INFINITY);
                assert!((-1.0 as $type).vectorizable_ln().is_nan());
                assert!((-infinity).vectorizable_ln().is_nan());
                assert!(nan.vectorizable_ln().is_nan());
                assert_eq!(infinity.vectorizable_ln_1p(), infinity);
                assert_eq!((-1.0 as $type).vectorizable_ln_1p(), <$type>::NEG_INFINITY);
                assert!((-2.0 as $type).vectorizable_ln_1p().is_nan());
                assert!(nan.vectorizable_ln_1p().is_nan());
                assert_eq!(infinity.vectorizable_tanh(), 1.0);
                assert_eq!((-infinity).vectorizable_tanh(), -1.0);
                assert!(nan.vectorizable_tanh().is_nan());
                assert_eq!(infinity.vectorizable_logistic(), 1.0);
                assert_eq!((-infinity).vectorizable_logistic(), 0.0);
                assert!(nan.vectorizable_logistic().is_nan());
                assert!(infinity.is_outside_trigonometric_range());
                assert!(nan.is_outside_trigonometric_range());
                assert!((1e30 as $type).is_outside_trigonometric_range());
                assert!(!(100.0 as $type).is_outside_trigonometric_range());
                // The sign of a zero is the sign of the result of the sine and the tangent.
                assert!((-0.0 as $type).vectorizable_sin().is_sign_negative());
                assert!((-0.0 as $type).vectorizable_tan().is_sign_negative());
                assert!((-0.0 as $type).vectorizable_tanh().is_sign_negative());
                assert_eq!((0.0 as $type).vectorizable_cos(), 1.0);
            }
        };
    }

    check_exceptional_values!(f32, exceptional_values_f32);
    check_exceptional_values!(f64, exceptional_values_f64);
}
