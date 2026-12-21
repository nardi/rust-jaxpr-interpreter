//! The elementwise primitives with one operand, such as `sin` and `neg`.
//!
//! These primitives keep the shape of the operand. Most also keep the dtype, and `is_finite`
//! returns a boolean array. The cast `convert_element_type` is in `conversion`, because its
//! parameter selects the output dtype. The special functions `erf_inv` and `digamma` have no
//! implementation in the standard library or `libm`, so this module contains their approximations.

use ndarray::{CowArray, IxDyn};

use super::complex::{
    compute_complex_acos, compute_complex_acosh, compute_complex_asin, compute_complex_asinh,
    compute_complex_tan, compute_complex_tanh, divide_complex,
};
use super::special::{bessel_i0e, bessel_i1e, evaluate_in_double};
use num_complex::Complex;
use num_traits::{AsPrimitive, Float, FloatConst};
use pyo3::{
    PyResult,
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::PyDict,
};

use super::arithmetic::XlaArithmetic;
use super::conversion::ConvertElementType;
use crate::dtype::{
    DType, DynValue, create_unsupported_dtype_error, dispatch_elementwise_unary,
    dispatch_elementwise_unary_into, dispatch_elementwise_unary_with_fallback,
};
use crate::parse::parse_parameter;
use crate::simd::VectorizableFloat;

/// An elementwise primitive with one operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOperation {
    IntegerPow {
        exponent: i32,
    },
    Sin,
    Tanh,
    Sinh,
    Exp,
    Log,
    Sqrt,
    Abs,
    Neg,
    Copy,
    Not,
    IsFinite,
    // The trigonometric and inverse trigonometric functions, and the hyperbolic functions.
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Cosh,
    Asinh,
    Acosh,
    Atanh,
    // The exponential, logarithmic and logistic functions.
    Exp2,
    Expm1,
    Log1p,
    Logistic,
    // The power functions with the exponent 2, 1/2 and 1/3.
    Square,
    Rsqrt,
    Cbrt,
    // The sign and the rounding to an integer value.
    Sign,
    Floor,
    Ceil,
    Round {
        rounding_method: RoundingMethod,
    },
    // The bit operations on the integer representation of each element.
    PopulationCount,
    Clz,
    // The error function, its complement and its inverse, and the log gamma and digamma functions.
    Erf,
    Erfc,
    ErfInv,
    Lgamma,
    Digamma,
    /// The `bessel_i0e` primitive, the exponentially scaled modified Bessel function of order zero.
    BesselI0e,
    /// The `bessel_i1e` primitive, the exponentially scaled modified Bessel function of order one.
    BesselI1e,
    // The parts of a complex number and its conjugate.
    Real,
    Imag,
    Conj,
}

/// The tie-breaking rule of the primitive `round`, as the `jax.lax.RoundingMethod` enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoundingMethod {
    /// Round a value that is halfway between two integers to the integer farther from zero.
    AwayFromZero,
    /// Round a value that is halfway between two integers to the even integer.
    ToNearestEven,
}

impl UnaryOperation {
    /// Map a primitive name to an operation, or return `None` for a name of another family.
    pub fn parse(name: &str, parameters: &Bound<'_, PyDict>) -> PyResult<Option<Self>> {
        let operation = match name {
            "integer_pow" => UnaryOperation::IntegerPow {
                exponent: parse_parameter(parameters, "y")?,
            },
            "sin" => UnaryOperation::Sin,
            "tanh" => UnaryOperation::Tanh,
            "sinh" => UnaryOperation::Sinh,
            "exp" => UnaryOperation::Exp,
            "log" => UnaryOperation::Log,
            "sqrt" => UnaryOperation::Sqrt,
            "abs" => UnaryOperation::Abs,
            "neg" => UnaryOperation::Neg,
            "copy" => UnaryOperation::Copy,
            "not" => UnaryOperation::Not,
            "is_finite" => UnaryOperation::IsFinite,
            "cos" => UnaryOperation::Cos,
            "tan" => UnaryOperation::Tan,
            "asin" => UnaryOperation::Asin,
            "acos" => UnaryOperation::Acos,
            "atan" => UnaryOperation::Atan,
            "cosh" => UnaryOperation::Cosh,
            "asinh" => UnaryOperation::Asinh,
            "acosh" => UnaryOperation::Acosh,
            "atanh" => UnaryOperation::Atanh,
            "exp2" => UnaryOperation::Exp2,
            "expm1" => UnaryOperation::Expm1,
            "log1p" => UnaryOperation::Log1p,
            "logistic" => UnaryOperation::Logistic,
            "square" => UnaryOperation::Square,
            "rsqrt" => UnaryOperation::Rsqrt,
            "cbrt" => UnaryOperation::Cbrt,
            "sign" => UnaryOperation::Sign,
            "floor" => UnaryOperation::Floor,
            "ceil" => UnaryOperation::Ceil,
            "round" => UnaryOperation::Round {
                rounding_method: parse_rounding_method(parameters)?,
            },
            "population_count" => UnaryOperation::PopulationCount,
            "clz" => UnaryOperation::Clz,
            "erf" => UnaryOperation::Erf,
            "erfc" => UnaryOperation::Erfc,
            "erf_inv" => UnaryOperation::ErfInv,
            "lgamma" => UnaryOperation::Lgamma,
            "digamma" => UnaryOperation::Digamma,
            "bessel_i0e" => UnaryOperation::BesselI0e,
            "bessel_i1e" => UnaryOperation::BesselI1e,
            "real" => UnaryOperation::Real,
            "imag" => UnaryOperation::Imag,
            "conj" => UnaryOperation::Conj,
            _ => return Ok(None),
        };
        Ok(Some(operation))
    }

    /// Return the JAX name of the primitive, for error messages.
    pub fn name(self) -> &'static str {
        match self {
            UnaryOperation::IntegerPow { .. } => "integer_pow",
            UnaryOperation::Sin => "sin",
            UnaryOperation::Tanh => "tanh",
            UnaryOperation::Sinh => "sinh",
            UnaryOperation::Exp => "exp",
            UnaryOperation::Log => "log",
            UnaryOperation::Sqrt => "sqrt",
            UnaryOperation::Abs => "abs",
            UnaryOperation::Neg => "neg",
            UnaryOperation::Copy => "copy",
            UnaryOperation::Not => "not",
            UnaryOperation::IsFinite => "is_finite",
            UnaryOperation::Cos => "cos",
            UnaryOperation::Tan => "tan",
            UnaryOperation::Asin => "asin",
            UnaryOperation::Acos => "acos",
            UnaryOperation::Atan => "atan",
            UnaryOperation::Cosh => "cosh",
            UnaryOperation::Asinh => "asinh",
            UnaryOperation::Acosh => "acosh",
            UnaryOperation::Atanh => "atanh",
            UnaryOperation::Exp2 => "exp2",
            UnaryOperation::Expm1 => "expm1",
            UnaryOperation::Log1p => "log1p",
            UnaryOperation::Logistic => "logistic",
            UnaryOperation::Square => "square",
            UnaryOperation::Rsqrt => "rsqrt",
            UnaryOperation::Cbrt => "cbrt",
            UnaryOperation::Sign => "sign",
            UnaryOperation::Floor => "floor",
            UnaryOperation::Ceil => "ceil",
            UnaryOperation::Round { .. } => "round",
            UnaryOperation::PopulationCount => "population_count",
            UnaryOperation::Clz => "clz",
            UnaryOperation::Erf => "erf",
            UnaryOperation::Erfc => "erfc",
            UnaryOperation::ErfInv => "erf_inv",
            UnaryOperation::Lgamma => "lgamma",
            UnaryOperation::Digamma => "digamma",
            UnaryOperation::BesselI0e => "bessel_i0e",
            UnaryOperation::BesselI1e => "bessel_i1e",
            UnaryOperation::Real => "real",
            UnaryOperation::Imag => "imag",
            UnaryOperation::Conj => "conj",
        }
    }

    /// Apply the operation to each element of `value` and return the owned result.
    pub fn evaluate<'r>(self, value: &DynValue) -> PyResult<DynValue<'r>> {
        let name = self.name();
        // The complex dtypes have their own implementations. The conjugate of a real value is a
        // complex value.
        match (self, value) {
            (_, DynValue::C64(array)) => {
                return self.evaluate_complex(array, DynValue::C64, DynValue::F32);
            }
            (_, DynValue::C128(array)) => {
                return self.evaluate_complex(array, DynValue::C128, DynValue::F64);
            }
            (UnaryOperation::Conj, DynValue::F32(_) | DynValue::F64(_)) => {
                let target = if value.dtype() == DType::F32 {
                    DType::C64
                } else {
                    DType::C128
                };
                let complex_value = ConvertElementType { new_dtype: target }.evaluate(value);
                return self.evaluate(&complex_value);
            }
            _ => {}
        }
        match self {
            UnaryOperation::IntegerPow { exponent } => evaluate_integer_pow(exponent, value),
            UnaryOperation::Sin => {
                dispatch_elementwise_unary_with_fallback!(name, value, {
                    [F32, F64] => |element| element.vectorizable_sin(),
                        if element.is_outside_trigonometric_range(),
                        else element.sin(),
                })
            }
            UnaryOperation::Tanh => {
                dispatch_elementwise_unary!(name, value, {
                    [F32, F64] => |element| element.vectorizable_tanh()
                })
            }
            UnaryOperation::Sinh => {
                dispatch_elementwise_unary!(name, value, { [F32, F64] => |element| element.sinh() })
            }
            UnaryOperation::Exp => {
                dispatch_elementwise_unary!(name, value, {
                    [F32, F64] => |element| element.vectorizable_exp()
                })
            }
            UnaryOperation::Log => {
                dispatch_elementwise_unary!(name, value, {
                    [F32, F64] => |element| element.vectorizable_ln()
                })
            }
            UnaryOperation::Sqrt => {
                dispatch_elementwise_unary!(name, value, { [F32, F64] => |element| element.sqrt() })
            }
            // The absolute value of the smallest signed integer wraps around to itself, as in XLA.
            UnaryOperation::Abs => dispatch_elementwise_unary!(name, value, {
                [I8, I16, I32, I64] => |element| element.wrapping_abs(),
                [F32, F64] => |element| element.abs(),
            }),
            UnaryOperation::Neg => dispatch_elementwise_unary!(name, value, {
                [I8, I16, I32, I64, U8, U16, U32, U64, F32, F64] => |element| element.xla_neg(),
            }),
            // `copy` returns the value unchanged for every dtype.
            UnaryOperation::Copy => Ok(value.view().into_owned()),
            // The Rust `!` operator is the logical not on booleans and the bitwise not on
            // integers, as the JAX `not` primitive is.
            UnaryOperation::Not => dispatch_elementwise_unary!(name, value, {
                [Bool, I8, I16, I32, I64, U8, U16, U32, U64] => |element| !element,
            }),
            UnaryOperation::IsFinite => dispatch_elementwise_unary_into!(name, value, Bool, {
                [F32, F64] => |element| element.is_finite(),
            }),
            UnaryOperation::Cos => {
                dispatch_elementwise_unary_with_fallback!(name, value, {
                    [F32, F64] => |element| element.vectorizable_cos(),
                        if element.is_outside_trigonometric_range(),
                        else element.cos(),
                })
            }
            UnaryOperation::Tan => {
                dispatch_elementwise_unary_with_fallback!(name, value, {
                    [F32, F64] => |element| element.vectorizable_tan(),
                        if element.is_outside_trigonometric_range(),
                        else element.tan(),
                })
            }
            UnaryOperation::Asin => {
                dispatch_elementwise_unary!(name, value, { [F32, F64] => |element| element.asin() })
            }
            UnaryOperation::Acos => {
                dispatch_elementwise_unary!(name, value, { [F32, F64] => |element| element.acos() })
            }
            UnaryOperation::Atan => {
                dispatch_elementwise_unary!(name, value, { [F32, F64] => |element| element.atan() })
            }
            UnaryOperation::Cosh => {
                dispatch_elementwise_unary!(name, value, { [F32, F64] => |element| element.cosh() })
            }
            UnaryOperation::Asinh => {
                dispatch_elementwise_unary!(name, value, {
                    [F32, F64] => |element| element.asinh()
                })
            }
            UnaryOperation::Acosh => {
                dispatch_elementwise_unary!(name, value, {
                    [F32, F64] => |element| element.acosh()
                })
            }
            UnaryOperation::Atanh => {
                dispatch_elementwise_unary!(name, value, {
                    [F32, F64] => |element| element.atanh()
                })
            }
            UnaryOperation::Exp2 => {
                dispatch_elementwise_unary!(name, value, {
                    [F32, F64] => |element| element.vectorizable_exp2()
                })
            }
            UnaryOperation::Expm1 => {
                dispatch_elementwise_unary!(name, value, {
                    [F32, F64] => |element| element.vectorizable_exp_m1()
                })
            }
            UnaryOperation::Log1p => {
                dispatch_elementwise_unary!(name, value, {
                    [F32, F64] => |element| element.vectorizable_ln_1p()
                })
            }
            // The logistic function is `1 / (1 + exp(-x))`, which saturates to 0 and 1 for large
            // magnitudes, as the JAX `logistic` primitive does.
            UnaryOperation::Logistic => dispatch_elementwise_unary!(name, value, {
                [F32, F64] => |element| element.vectorizable_logistic(),
            }),
            // The square of a signed or unsigned integer wraps around on overflow, as in XLA.
            UnaryOperation::Square => dispatch_elementwise_unary!(name, value, {
                [I8, I16, I32, I64, U8, U16, U32, U64] => |element| element.xla_mul(element),
                [F32, F64] => |element| element * element,
            }),
            UnaryOperation::Rsqrt => dispatch_elementwise_unary!(name, value, {
                [F32, F64] => |element| element.sqrt().recip(),
            }),
            UnaryOperation::Cbrt => {
                dispatch_elementwise_unary!(name, value, { [F32, F64] => |element| element.cbrt() })
            }
            // The sign of a float keeps the sign of a zero and the NaN, as the JAX `sign`
            // primitive does. The sign of an unsigned integer is 0 or 1.
            UnaryOperation::Sign => dispatch_elementwise_unary!(name, value, {
                [I8, I16, I32, I64] => |element| element.signum(),
                [U8, U16, U32, U64] => |element| element.min(1),
                [F32, F64] => |element| evaluate_float_sign(element),
            }),
            UnaryOperation::Floor => {
                dispatch_elementwise_unary!(name, value, {
                    [F32, F64] => |element| element.floor()
                })
            }
            UnaryOperation::Ceil => {
                dispatch_elementwise_unary!(name, value, { [F32, F64] => |element| element.ceil() })
            }
            UnaryOperation::Round { rounding_method } => match rounding_method {
                RoundingMethod::AwayFromZero => dispatch_elementwise_unary!(name, value, {
                    [F32, F64] => |element| element.round(),
                }),
                RoundingMethod::ToNearestEven => dispatch_elementwise_unary!(name, value, {
                    [F32, F64] => |element| element.round_ties_even(),
                }),
            },
            // The population count and the leading zero count use the bit pattern of each
            // element, so a negative signed integer counts its sign bits.
            UnaryOperation::PopulationCount => dispatch_elementwise_unary!(name, value, {
                [I8] => |element| element.count_ones() as i8,
                [I16] => |element| element.count_ones() as i16,
                [I32] => |element| element.count_ones() as i32,
                [I64] => |element| element.count_ones() as i64,
                [U8] => |element| element.count_ones() as u8,
                [U16] => |element| element.count_ones() as u16,
                [U32] => |element| element.count_ones(),
                [U64] => |element| element.count_ones() as u64,
            }),
            UnaryOperation::Clz => dispatch_elementwise_unary!(name, value, {
                [I8] => |element| element.leading_zeros() as i8,
                [I16] => |element| element.leading_zeros() as i16,
                [I32] => |element| element.leading_zeros() as i32,
                [I64] => |element| element.leading_zeros() as i64,
                [U8] => |element| element.leading_zeros() as u8,
                [U16] => |element| element.leading_zeros() as u16,
                [U32] => |element| element.leading_zeros(),
                [U64] => |element| element.leading_zeros() as u64,
            }),
            UnaryOperation::Erf => dispatch_elementwise_unary!(name, value, {
                [F32] => |element| libm::erff(element),
                [F64] => |element| libm::erf(element),
            }),
            UnaryOperation::Erfc => dispatch_elementwise_unary!(name, value, {
                [F32] => |element| libm::erfcf(element),
                [F64] => |element| libm::erfc(element),
            }),
            UnaryOperation::ErfInv => dispatch_elementwise_unary!(name, value, {
                [F32] => |element| evaluate_erf_inv(element),
                [F64] => |element| refine_erf_inv(element, evaluate_erf_inv(element)),
            }),
            UnaryOperation::Lgamma => dispatch_elementwise_unary!(name, value, {
                [F32] => |element| libm::lgammaf(element),
                [F64] => |element| libm::lgamma(element),
            }),
            // The single precision digamma is computed in double precision and rounded.
            UnaryOperation::Digamma => dispatch_elementwise_unary!(name, value, {
                [F32] => |element| evaluate_digamma(f64::from(element)) as f32,
                [F64] => |element| evaluate_digamma(element),
            }),
            // The Bessel functions compute in double precision and round the result.
            UnaryOperation::BesselI0e => dispatch_elementwise_unary!(name, value, {
                [F32, F64] => |element| evaluate_in_double(bessel_i0e, element),
            }),
            UnaryOperation::BesselI1e => dispatch_elementwise_unary!(name, value, {
                [F32, F64] => |element| evaluate_in_double(bessel_i1e, element),
            }),
            // The parts of a real value do not exist. The complex operands returned above.
            UnaryOperation::Real | UnaryOperation::Imag | UnaryOperation::Conj => {
                Err(create_unsupported_dtype_error(name, value))
            }
        }
    }

    /// Apply the operation to each element of a complex array. The constructor of the result is
    /// `wrap_complex` for a complex result and `wrap_real` for a real result.
    ///
    /// The operations that have no definition for complex numbers raise `TypeError`.
    fn evaluate_complex<'r, T: Float + FloatConst>(
        self,
        array: &CowArray<Complex<T>, IxDyn>,
        wrap_complex: fn(CowArray<'r, Complex<T>, IxDyn>) -> DynValue<'r>,
        wrap_real: fn(CowArray<'r, T, IxDyn>) -> DynValue<'r>,
    ) -> PyResult<DynValue<'r>> {
        let complex_function: fn(Complex<T>) -> Complex<T> = match self {
            UnaryOperation::Real => return Ok(wrap_real(array.mapv(|element| element.re).into())),
            UnaryOperation::Imag => return Ok(wrap_real(array.mapv(|element| element.im).into())),
            UnaryOperation::Abs => return Ok(wrap_real(array.mapv(Complex::norm).into())),
            UnaryOperation::IntegerPow { exponent } => {
                return Ok(wrap_complex(
                    array.mapv(|element| element.powi(exponent)).into(),
                ));
            }
            UnaryOperation::Neg => |element| -element,
            UnaryOperation::Copy => |element| element,
            UnaryOperation::Conj => |element| element.conj(),
            UnaryOperation::Square => |element| element * element,
            UnaryOperation::Exp => |element| element.exp(),
            UnaryOperation::Log => |element| element.ln(),
            UnaryOperation::Sqrt => |element| element.sqrt(),
            UnaryOperation::Sin => |element| element.sin(),
            UnaryOperation::Cos => |element| element.cos(),
            UnaryOperation::Tan => compute_complex_tan,
            UnaryOperation::Sinh => |element| element.sinh(),
            UnaryOperation::Cosh => |element| element.cosh(),
            UnaryOperation::Tanh => compute_complex_tanh,
            UnaryOperation::Asin => compute_complex_asin,
            UnaryOperation::Acos => compute_complex_acos,
            UnaryOperation::Atan => |element| element.atan(),
            UnaryOperation::Asinh => compute_complex_asinh,
            UnaryOperation::Acosh => compute_complex_acosh,
            UnaryOperation::Atanh => |element| element.atanh(),
            UnaryOperation::Exp2 => |element| (element * Complex::new(T::LN_2(), T::zero())).exp(),
            UnaryOperation::Rsqrt => {
                |element| divide_complex(Complex::new(T::one(), T::zero()), element.sqrt())
            }
            UnaryOperation::Expm1 => |element| element.exp() - Complex::new(T::one(), T::zero()),
            UnaryOperation::Log1p => |element| (element + Complex::new(T::one(), T::zero())).ln(),
            UnaryOperation::Logistic => |element| {
                let one = Complex::new(T::one(), T::zero());
                divide_complex(one, one + (-element).exp())
            },
            UnaryOperation::Sign => |element| evaluate_complex_sign(element),
            _ => {
                return Err(PyTypeError::new_err(format!(
                    "The primitive `{}` is not supported for complex dtypes.",
                    self.name()
                )));
            }
        };
        Ok(wrap_complex(array.mapv(complex_function).into()))
    }
}

/// Return the complex number with the same angle and the magnitude 1, or 0 for 0.
///
/// This is the sign of a complex number, which is `z / abs(z)`. A NaN in either part returns NaN.
fn evaluate_complex_sign<T: Float>(element: Complex<T>) -> Complex<T> {
    let magnitude = element.norm();
    if magnitude == T::zero() {
        element
    } else {
        Complex::new(element.re / magnitude, element.im / magnitude)
    }
}

/// Read the `rounding_method` parameter of `round`, which is an integer enum value.
fn parse_rounding_method(parameters: &Bound<'_, PyDict>) -> PyResult<RoundingMethod> {
    let value: i64 = parse_parameter(parameters, "rounding_method")?;
    match value {
        0 => Ok(RoundingMethod::AwayFromZero),
        1 => Ok(RoundingMethod::ToNearestEven),
        _ => Err(PyValueError::new_err(format!(
            "The rounding method {value} is not supported."
        ))),
    }
}

/// Raise each element to an integer power.
///
/// An integer array can only be raised to a nonnegative power, because a negative power does not
/// have an integer result. Integer powers wrap around on overflow, as in XLA.
fn evaluate_integer_pow<'r>(exponent: i32, value: &DynValue) -> PyResult<DynValue<'r>> {
    if value.dtype().is_integer() && exponent < 0 {
        return Err(PyValueError::new_err(format!(
            "The primitive `integer_pow` with the negative exponent {exponent} is not supported \
             for integer dtypes."
        )));
    }
    // The exponent is nonnegative when the integer arm is reached, so the cast is exact.
    let integer_exponent = exponent.unsigned_abs();
    dispatch_elementwise_unary!("integer_pow", value, {
        [I8, I16, I32, I64, U8, U16, U32, U64] => |element| element.wrapping_pow(integer_exponent),
        [F32, F64] => |element| element.powi(exponent),
    })
}

/// Return `1` for a positive float, `-1` for a negative float, and the input itself otherwise.
///
/// The input itself is a zero with its sign or a NaN, so the result keeps both.
pub(crate) fn evaluate_float_sign<T: Float>(element: T) -> T {
    if element > T::zero() {
        T::one()
    } else if element < T::zero() {
        -T::one()
    } else {
        element
    }
}

/// Coefficients of the polynomial for `w < 5`, from the highest degree to the constant term.
const ERF_INV_SMALL_COEFFICIENTS: [f64; 9] = [
    2.81022636e-08,
    3.43273939e-07,
    -3.5233877e-06,
    -4.39150654e-06,
    0.00021858087,
    -0.00125372503,
    -0.00417768164,
    0.246640727,
    1.50140941,
];

/// Coefficients of the polynomial for `w >= 5`, from the highest degree to the constant term.
const ERF_INV_LARGE_COEFFICIENTS: [f64; 9] = [
    -0.000200214257,
    0.000100950558,
    0.00134934322,
    -0.00367342844,
    0.00573950773,
    -0.0076224613,
    0.00943887047,
    1.00167406,
    2.83297682,
];

/// Evaluate a polynomial with Horner's method, with the highest degree coefficient first.
fn evaluate_polynomial<T: Float>(coefficients: &[T], variable: T) -> T {
    coefficients
        .iter()
        .fold(T::zero(), |accumulator, &coefficient| {
            accumulator * variable + coefficient
        })
}

/// Approximate the inverse error function of an element in the open interval (-1, 1).
///
/// The approximation is the single precision approximation of Giles, which is accurate to about
/// 1e-7 relative error. Its arithmetic runs in the precision of `T`.
fn evaluate_erf_inv_approximation<T>(element: T) -> T
where
    T: Float + 'static,
    f64: AsPrimitive<T>,
{
    let small_coefficients: [T; 9] =
        ERF_INV_SMALL_COEFFICIENTS.map(|coefficient| coefficient.as_());
    let large_coefficients: [T; 9] =
        ERF_INV_LARGE_COEFFICIENTS.map(|coefficient| coefficient.as_());
    let one: T = 1.0_f64.as_();
    let five: T = 5.0_f64.as_();
    let w = -((one - element) * (one + element)).ln();
    let polynomial = if w < five {
        let shifted: T = w - 2.5_f64.as_();
        evaluate_polynomial(&small_coefficients, shifted)
    } else {
        let shifted: T = w.sqrt() - 3.0_f64.as_();
        evaluate_polynomial(&large_coefficients, shifted)
    };
    polynomial * element
}

/// Compute the inverse error function of an element with the Giles approximation.
///
/// The result is infinite for an element of +1 or -1, and NaN for an element outside [-1, 1]. The
/// Giles approximation alone is used for the single precision dtype, so the result has a relative
/// error of about 1e-7.
pub(super) fn evaluate_erf_inv<T>(element: T) -> T
where
    T: Float + 'static,
    f64: AsPrimitive<T>,
{
    if element.is_nan() || element.abs() > T::one() {
        return T::nan();
    }
    if element.abs() == T::one() {
        return T::infinity().copysign(element);
    }
    evaluate_erf_inv_approximation(element)
}

/// Refine an estimate of the inverse error function with Newton iterations.
///
/// The iterations solve `erf(x) = magnitude` for magnitudes up to 0.5. Above that they solve
/// `ln(erfc(x)) = ln(1 - magnitude)`, because `erf` rounds to 1 in the tail and the logarithm
/// keeps the Newton steps close to linear. The non-finite estimates for the boundary values and
/// for NaN are returned unchanged.
pub(super) fn refine_erf_inv(element: f64, estimate: f64) -> f64 {
    if !estimate.is_finite() {
        return estimate;
    }
    let magnitude = element.abs();
    let derivative_scale = 2.0 / std::f64::consts::PI.sqrt();
    let mut refined = estimate.abs();
    for _ in 0..4 {
        let density = derivative_scale * (-refined * refined).exp();
        if magnitude <= 0.5 {
            refined -= (libm::erf(refined) - magnitude) / density;
        } else {
            // The difference `1 - magnitude` is exact for a magnitude in [0.5, 1].
            let complement = libm::erfc(refined);
            refined += ((complement.ln() - (1.0 - magnitude).ln()) * complement) / density;
        }
    }
    refined.copysign(element)
}

/// Compute the digamma function, the derivative of the log gamma function, in double precision.
///
/// The result is negative infinity for zero, and NaN for a negative integer and for NaN. Negative
/// inputs use the reflection formula, and positive inputs shift to at least 10 with the recurrence
/// before the asymptotic series.
pub(super) fn evaluate_digamma(element: f64) -> f64 {
    if element == 0.0 {
        return f64::NEG_INFINITY;
    }
    if element < 0.0 && element == element.floor() {
        return f64::NAN;
    }
    if element < 0.0 {
        // The distance to the nearest integer keeps the argument of the tangent small.
        let distance = element - element.round();
        return evaluate_digamma(1.0 - element)
            - std::f64::consts::PI / (std::f64::consts::PI * distance).tan();
    }
    let mut shifted = element;
    let mut recurrence_sum = 0.0;
    while shifted < 10.0 {
        recurrence_sum -= 1.0 / shifted;
        shifted += 1.0;
    }
    recurrence_sum + evaluate_digamma_asymptotic(shifted)
}

/// Evaluate the asymptotic series of the digamma function for a large positive element.
///
/// The series is accurate to double precision for elements of at least 10.
fn evaluate_digamma_asymptotic(element: f64) -> f64 {
    let inverse = 1.0 / element;
    // The coefficients are the Bernoulli numbers B2 to B14, divided by 2k.
    let squared = inverse * inverse;
    let series = squared
        * (1.0 / 12.0
            - squared
                * (1.0 / 120.0
                    - squared
                        * (1.0 / 252.0
                            - squared
                                * (1.0 / 240.0
                                    - squared
                                        * (1.0 / 132.0
                                            - squared * (691.0 / 32760.0 - squared / 12.0))))));
    element.ln() - 0.5 * inverse - series
}

#[cfg(test)]
mod tests {
    //! Tests for the elementwise primitives with one operand.

    use super::{
        RoundingMethod, UnaryOperation, evaluate_digamma, evaluate_erf_inv, evaluate_float_sign,
        refine_erf_inv,
    };
    use crate::dtype::assert_value_eq;
    use crate::dtype::{DType, DynValue};
    use ndarray::array;
    use num_complex::Complex;
    use pyo3::exceptions::PyTypeError;
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::{PyDictMethods, Python};
    use pyo3::types::PyDict;

    /// The `integer_pow` operation raises each `int32` element to the exponent.
    #[test]
    fn integer_pow_raises_int32_elements() {
        let operation = UnaryOperation::IntegerPow { exponent: 2 };
        let value = DynValue::I32(array![2, -3].into_dyn().into());
        let result = operation.evaluate(&value).unwrap();
        assert_value_eq!(result, I32, array![4, 9].into_dyn());
    }

    /// The `integer_pow` operation raises a `ValueError` for a negative exponent on integers.
    #[test]
    fn integer_pow_rejects_negative_exponent_for_integers() {
        Python::initialize();
        Python::attach(|py| {
            let operation = UnaryOperation::IntegerPow { exponent: -1 };
            let value = DynValue::I32(array![2].into_dyn().into());
            let error = operation.evaluate(&value).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
            assert!(error.to_string().contains("negative exponent -1"));
        });
    }

    /// The `integer_pow` operation raises a `TypeError` for a boolean array.
    #[test]
    fn integer_pow_rejects_boolean_operand() {
        Python::initialize();
        Python::attach(|py| {
            let operation = UnaryOperation::IntegerPow { exponent: 2 };
            let value = DynValue::Bool(array![true].into_dyn().into());
            let error = operation.evaluate(&value).unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }

    /// The `not` operation inverts the bits of each `int64` element.
    #[test]
    fn not_inverts_int64_bits() {
        let value = DynValue::I64(array![0, 5].into_dyn().into());
        let result = UnaryOperation::Not.evaluate(&value).unwrap();
        assert_value_eq!(result, I64, array![-1, -6].into_dyn());
    }

    /// The `not` operation raises a `TypeError` for a `float32` array.
    #[test]
    fn not_rejects_float32_operand() {
        Python::initialize();
        Python::attach(|py| {
            let value = DynValue::F32(array![1.0].into_dyn().into());
            let error = UnaryOperation::Not.evaluate(&value).unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }

    /// The `is_finite` operation returns false for an infinite `float64` element.
    #[test]
    fn is_finite_marks_infinite_float64() {
        let value = DynValue::F64(array![1.0, f64::INFINITY].into_dyn().into());
        let result = UnaryOperation::IsFinite.evaluate(&value).unwrap();
        assert_value_eq!(result, Bool, array![true, false].into_dyn());
    }

    /// The `is_finite` operation raises a `TypeError` for an `int32` array.
    #[test]
    fn is_finite_rejects_int32_operand() {
        Python::initialize();
        Python::attach(|py| {
            let value = DynValue::I32(array![1].into_dyn().into());
            let error = UnaryOperation::IsFinite.evaluate(&value).unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }

    /// The `round` operation with the `ToNearestEven` method rounds halfway values to even.
    #[test]
    fn round_to_nearest_even_breaks_ties_to_even() {
        let operation = UnaryOperation::Round {
            rounding_method: RoundingMethod::ToNearestEven,
        };
        let value = DynValue::F64(array![2.5, 3.5, -0.5].into_dyn().into());
        let result = operation.evaluate(&value).unwrap();
        assert_value_eq!(result, F64, array![2.0, 4.0, -0.0].into_dyn());
    }

    /// The `parse` function raises a `ValueError` for an unknown rounding method.
    #[test]
    fn parse_round_rejects_unknown_rounding_method() {
        Python::initialize();
        Python::attach(|py| {
            let parameters = PyDict::new(py);
            parameters.set_item("rounding_method", 2).unwrap();
            let error = UnaryOperation::parse("round", &parameters).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
            assert!(error.to_string().contains("rounding method 2"));
        });
    }

    /// The `cos` operation raises a `TypeError` for an `int32` array.
    #[test]
    fn cos_rejects_int32_operand() {
        Python::initialize();
        Python::attach(|py| {
            let value = DynValue::I32(array![1].into_dyn().into());
            let error = UnaryOperation::Cos.evaluate(&value).unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }

    /// The `population_count` operation raises a `TypeError` for a `float32` array.
    #[test]
    fn population_count_rejects_float32_operand() {
        Python::initialize();
        Python::attach(|py| {
            let value = DynValue::F32(array![1.0].into_dyn().into());
            let error = UnaryOperation::PopulationCount
                .evaluate(&value)
                .unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }

    /// The `square` operation wraps around for an `int8` element, as in XLA.
    #[test]
    fn square_wraps_int8_on_overflow() {
        let value = DynValue::I8(array![16, -128].into_dyn().into());
        let result = UnaryOperation::Square.evaluate(&value).unwrap();
        assert_value_eq!(result, I8, array![0, 0].into_dyn());
    }

    /// The `sign` operation keeps the sign of a negative zero and the NaN.
    #[test]
    fn sign_keeps_negative_zero_and_nan() {
        assert!(evaluate_float_sign(-0.0_f64).is_sign_negative());
        assert_eq!(evaluate_float_sign(-0.0_f64), 0.0);
        assert!(evaluate_float_sign(f64::NAN).is_nan());
        assert_eq!(evaluate_float_sign(-3.0_f32), -1.0);
    }

    /// The `evaluate_erf_inv` function returns infinities at the boundary and NaN outside.
    #[test]
    fn erf_inv_boundary_and_out_of_domain() {
        assert_eq!(evaluate_erf_inv(1.0_f32), f32::INFINITY);
        assert_eq!(evaluate_erf_inv(-1.0_f64), f64::NEG_INFINITY);
        assert!(evaluate_erf_inv(1.5_f32).is_nan());
        assert!(evaluate_erf_inv(f64::NAN).is_nan());
        assert_eq!(evaluate_erf_inv(0.0_f64), 0.0);
    }

    /// The `refine_erf_inv` function reaches double precision in the central and the tail region.
    #[test]
    fn erf_inv_refinement_is_accurate_in_double_precision() {
        let central = refine_erf_inv(0.5, evaluate_erf_inv(0.5_f64));
        assert!((central - 0.476_936_276_204_469_9).abs() < 1e-14);
        let tail = refine_erf_inv(1.0 - 1e-10, evaluate_erf_inv(1.0 - 1e-10));
        assert!((tail - 4.572_824_958_9).abs() < 1e-8);
    }

    /// The `evaluate_digamma` function returns NaN at the poles and the reflection for negatives.
    #[test]
    fn digamma_poles_and_reflection() {
        assert_eq!(evaluate_digamma(0.0), f64::NEG_INFINITY);
        assert_eq!(evaluate_digamma(-0.0), f64::NEG_INFINITY);
        assert!(evaluate_digamma(-2.0).is_nan());
        assert!(evaluate_digamma(f64::NEG_INFINITY).is_nan());
        assert!((evaluate_digamma(1.0) + 0.577_215_664_901_532_9).abs() < 1e-14);
        assert!((evaluate_digamma(-2.5) - 1.103_156_640_645_243_3).abs() < 1e-12);
        assert_eq!(evaluate_digamma(f64::INFINITY), f64::INFINITY);
    }

    /// The `real` operation raises a `TypeError` for a real operand.
    #[test]
    fn real_part_rejects_real_operand() {
        Python::initialize();
        Python::attach(|py| {
            let value = DynValue::F32(array![1.0f32].into_dyn().into());
            let error = UnaryOperation::Real.evaluate(&value).unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }

    /// The `conj` operation converts a real operand to a complex result.
    #[test]
    fn conjugate_converts_real_operand_to_complex() {
        for (value, expected_dtype) in [
            (DynValue::F32(array![1.5f32].into_dyn().into()), DType::C64),
            (DynValue::F64(array![1.5f64].into_dyn().into()), DType::C128),
        ] {
            let result = UnaryOperation::Conj.evaluate(&value).unwrap();
            assert_eq!(result.dtype(), expected_dtype);
        }
    }

    /// An operation without a complex definition raises a `TypeError` for complex operands.
    #[test]
    fn erf_rejects_complex_operand() {
        Python::initialize();
        Python::attach(|py| {
            let value = DynValue::C64(array![Complex::new(1.0f32, 2.0)].into_dyn().into());
            let error = UnaryOperation::Erf.evaluate(&value).unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
            assert!(
                error
                    .to_string()
                    .contains("not supported for complex dtypes")
            );
        });
    }
}
