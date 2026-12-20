//! The elementwise primitives with two operands, such as `add` and `lt`.
//!
//! The operands are broadcast like NumPy arrays. Both operands have the same dtype, because JAX
//! inserts `convert_element_type` equations during tracing. The exception is `pow`, whose exponent
//! can be an integer of any dtype when the base is a float.

use num_complex::Complex;
use num_traits::{AsPrimitive, Float};
use pyo3::PyResult;

use super::arithmetic::{XlaArithmetic, XlaNextAfter, XlaShift};
use super::special::{evaluate_pair_in_double, igamma, igamma_grad_a, igammac, polygamma, zeta};
use crate::dtype::{
    DynValue, broadcast_zip, create_unsupported_dtypes_error, dispatch_elementwise_binary,
    dispatch_elementwise_binary_into,
};

/// An elementwise primitive with two operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOperation {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Max,
    /// The `min` primitive, which returns the smaller of two elements.
    Min,
    Lt,
    /// The `gt` primitive, which compares two elements for greater than.
    Gt,
    /// The `ge` primitive, which compares two elements for greater than or equal.
    Ge,
    /// The `le` primitive, which compares two elements for less than or equal.
    Le,
    Eq,
    /// The `ne` primitive, which compares two elements for inequality.
    Ne,
    And,
    Or,
    /// The `xor` primitive, which applies the exclusive or to booleans and integers.
    Xor,
    /// The `pow` primitive, which raises the base to the power of the exponent.
    Pow,
    /// The `atan2` primitive, which returns the angle of the point with the two coordinates.
    Atan2,
    /// The `nextafter` primitive, which returns the next float after the first operand in the
    /// direction of the second operand.
    NextAfter,
    /// The `complex` primitive, which joins the real and imaginary parts into complex numbers.
    Complex,
    /// The `shift_left` primitive, which shifts integers to the left.
    ShiftLeft,
    /// The `shift_right_arithmetic` primitive, which shifts integers to the right and fills with
    /// the highest bit.
    ShiftRightArithmetic,
    /// The `shift_right_logical` primitive, which shifts integers to the right and fills with zero
    /// bits.
    ShiftRightLogical,
    /// The `igamma` primitive, the regularized lower incomplete gamma function.
    Igamma,
    /// The `igammac` primitive, the regularized upper incomplete gamma function.
    Igammac,
    /// The `igamma_grad_a` primitive, the derivative of `igamma` with respect to its shape.
    IgammaGradA,
    /// The `zeta` primitive, the Hurwitz zeta function.
    Zeta,
    /// The `polygamma` primitive, the derivative of the digamma function of a given order.
    Polygamma,
}

impl BinaryOperation {
    /// Map a primitive name to an operation, or return `None` for a name of another family.
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "add" => Some(BinaryOperation::Add),
            "sub" => Some(BinaryOperation::Sub),
            "mul" => Some(BinaryOperation::Mul),
            "div" => Some(BinaryOperation::Div),
            "rem" => Some(BinaryOperation::Rem),
            "max" => Some(BinaryOperation::Max),
            "min" => Some(BinaryOperation::Min),
            "lt" => Some(BinaryOperation::Lt),
            "gt" => Some(BinaryOperation::Gt),
            "ge" => Some(BinaryOperation::Ge),
            "le" => Some(BinaryOperation::Le),
            "eq" => Some(BinaryOperation::Eq),
            "ne" => Some(BinaryOperation::Ne),
            "and" => Some(BinaryOperation::And),
            "or" => Some(BinaryOperation::Or),
            "xor" => Some(BinaryOperation::Xor),
            "pow" => Some(BinaryOperation::Pow),
            "atan2" => Some(BinaryOperation::Atan2),
            "nextafter" => Some(BinaryOperation::NextAfter),
            "complex" => Some(BinaryOperation::Complex),
            "shift_left" => Some(BinaryOperation::ShiftLeft),
            "shift_right_arithmetic" => Some(BinaryOperation::ShiftRightArithmetic),
            "shift_right_logical" => Some(BinaryOperation::ShiftRightLogical),
            "igamma" => Some(BinaryOperation::Igamma),
            "igammac" => Some(BinaryOperation::Igammac),
            "igamma_grad_a" => Some(BinaryOperation::IgammaGradA),
            "zeta" => Some(BinaryOperation::Zeta),
            "polygamma" => Some(BinaryOperation::Polygamma),
            _ => None,
        }
    }

    /// Return the JAX name of the primitive, for error messages.
    pub fn name(self) -> &'static str {
        match self {
            BinaryOperation::Add => "add",
            BinaryOperation::Sub => "sub",
            BinaryOperation::Mul => "mul",
            BinaryOperation::Div => "div",
            BinaryOperation::Rem => "rem",
            BinaryOperation::Max => "max",
            BinaryOperation::Min => "min",
            BinaryOperation::Lt => "lt",
            BinaryOperation::Gt => "gt",
            BinaryOperation::Ge => "ge",
            BinaryOperation::Le => "le",
            BinaryOperation::Eq => "eq",
            BinaryOperation::Ne => "ne",
            BinaryOperation::And => "and",
            BinaryOperation::Or => "or",
            BinaryOperation::Xor => "xor",
            BinaryOperation::Pow => "pow",
            BinaryOperation::Atan2 => "atan2",
            BinaryOperation::NextAfter => "nextafter",
            BinaryOperation::Complex => "complex",
            BinaryOperation::ShiftLeft => "shift_left",
            BinaryOperation::ShiftRightArithmetic => "shift_right_arithmetic",
            BinaryOperation::ShiftRightLogical => "shift_right_logical",
            BinaryOperation::Igamma => "igamma",
            BinaryOperation::Igammac => "igammac",
            BinaryOperation::IgammaGradA => "igamma_grad_a",
            BinaryOperation::Zeta => "zeta",
            BinaryOperation::Polygamma => "polygamma",
        }
    }

    /// Apply the operation to each pair of broadcast elements and return the owned result.
    // The comparisons are also compiled for booleans, where `a < b` is the intended order
    // `false < true`.
    #[allow(clippy::bool_comparison)]
    pub fn evaluate<'r>(self, left: &DynValue, right: &DynValue) -> PyResult<DynValue<'r>> {
        let name = self.name();
        match self {
            BinaryOperation::Add => dispatch_elementwise_binary!(name, left, right, {
                [I8, I16, I32, I64, U8, U16, U32, U64, F32, F64, C64, C128] => |a, b| a.xla_add(b),
            }),
            BinaryOperation::Sub => dispatch_elementwise_binary!(name, left, right, {
                [I8, I16, I32, I64, U8, U16, U32, U64, F32, F64, C64, C128] => |a, b| a.xla_sub(b),
            }),
            BinaryOperation::Mul => dispatch_elementwise_binary!(name, left, right, {
                [I8, I16, I32, I64, U8, U16, U32, U64, F32, F64, C64, C128] => |a, b| a.xla_mul(b),
            }),
            BinaryOperation::Div => dispatch_elementwise_binary!(name, left, right, {
                [I8, I16, I32, I64, U8, U16, U32, U64, F32, F64, C64, C128] => |a, b| a.xla_div(b),
            }),
            BinaryOperation::Rem => dispatch_elementwise_binary!(name, left, right, {
                [I8, I16, I32, I64, U8, U16, U32, U64, F32, F64] => |a, b| a.xla_rem(b),
            }),
            BinaryOperation::Max => dispatch_elementwise_binary!(name, left, right, {
                [Bool, I8, I16, I32, I64, U8, U16, U32, U64] => |a, b| a.max(b),
                [F32, F64] => |a, b| select_maximum(a, b),
            }),
            BinaryOperation::Min => dispatch_elementwise_binary!(name, left, right, {
                [Bool, I8, I16, I32, I64, U8, U16, U32, U64] => |a, b| a.min(b),
                [F32, F64] => |a, b| select_minimum(a, b),
            }),
            BinaryOperation::Lt => dispatch_elementwise_binary_into!(name, left, right, Bool, {
                [Bool, I8, I16, I32, I64, U8, U16, U32, U64, F32, F64] => |a, b| a < b,
            }),
            BinaryOperation::Gt => dispatch_elementwise_binary_into!(name, left, right, Bool, {
                [Bool, I8, I16, I32, I64, U8, U16, U32, U64, F32, F64] => |a, b| a > b,
            }),
            BinaryOperation::Ge => dispatch_elementwise_binary_into!(name, left, right, Bool, {
                [Bool, I8, I16, I32, I64, U8, U16, U32, U64, F32, F64] => |a, b| a >= b,
            }),
            BinaryOperation::Le => dispatch_elementwise_binary_into!(name, left, right, Bool, {
                [Bool, I8, I16, I32, I64, U8, U16, U32, U64, F32, F64] => |a, b| a <= b,
            }),
            BinaryOperation::Eq => dispatch_elementwise_binary_into!(name, left, right, Bool, {
                [Bool, I8, I16, I32, I64, U8, U16, U32, U64, F32, F64, C64, C128] => |a, b| a == b,
            }),
            // NaN is not equal to any value, including itself, so `a != b` is true for NaN.
            BinaryOperation::Ne => dispatch_elementwise_binary_into!(name, left, right, Bool, {
                [Bool, I8, I16, I32, I64, U8, U16, U32, U64, F32, F64, C64, C128] => |a, b| a != b,
            }),
            // The Rust `&` and `|` operators are logical on booleans and bitwise on integers, as
            // the JAX `and` and `or` primitives are.
            BinaryOperation::And => dispatch_elementwise_binary!(name, left, right, {
                [Bool, I8, I16, I32, I64, U8, U16, U32, U64] => |a, b| a & b,
            }),
            BinaryOperation::Or => dispatch_elementwise_binary!(name, left, right, {
                [Bool, I8, I16, I32, I64, U8, U16, U32, U64] => |a, b| a | b,
            }),
            // The Rust `^` operator is logical on booleans and bitwise on integers, as the JAX
            // `xor` primitive is.
            BinaryOperation::Xor => dispatch_elementwise_binary!(name, left, right, {
                [Bool, I8, I16, I32, I64, U8, U16, U32, U64] => |a, b| a ^ b,
            }),
            BinaryOperation::Pow => evaluate_pow(name, left, right),
            BinaryOperation::Atan2 => dispatch_elementwise_binary!(name, left, right, {
                [F32, F64] => |a, b| a.atan2(b),
            }),
            BinaryOperation::NextAfter => dispatch_elementwise_binary!(name, left, right, {
                [F32, F64] => |a, b| a.xla_next_after(b),
            }),
            BinaryOperation::Complex => match (left, right) {
                (DynValue::F32(real), DynValue::F32(imaginary)) => Ok(DynValue::C64(
                    broadcast_zip(name, real, imaginary, Complex::new)?.into(),
                )),
                (DynValue::F64(real), DynValue::F64(imaginary)) => Ok(DynValue::C128(
                    broadcast_zip(name, real, imaginary, Complex::new)?.into(),
                )),
                (left, right) => Err(create_unsupported_dtypes_error(name, left, right)),
            },
            BinaryOperation::ShiftLeft => dispatch_elementwise_binary!(name, left, right, {
                [I8, I16, I32, I64, U8, U16, U32, U64] => |a, b| a.xla_shift_left(b),
            }),
            BinaryOperation::ShiftRightArithmetic => {
                dispatch_elementwise_binary!(name, left, right, {
                    [I8, I16, I32, I64, U8, U16, U32, U64] => |a, b| {
                        a.xla_shift_right_arithmetic(b)
                    },
                })
            }
            BinaryOperation::ShiftRightLogical => dispatch_elementwise_binary!(name, left, right, {
                [I8, I16, I32, I64, U8, U16, U32, U64] => |a, b| a.xla_shift_right_logical(b),
            }),
            // The special functions compute in double precision and round the result.
            BinaryOperation::Igamma => dispatch_elementwise_binary!(name, left, right, {
                [F32, F64] => |a, b| evaluate_pair_in_double(igamma, a, b),
            }),
            BinaryOperation::Igammac => dispatch_elementwise_binary!(name, left, right, {
                [F32, F64] => |a, b| evaluate_pair_in_double(igammac, a, b),
            }),
            BinaryOperation::IgammaGradA => dispatch_elementwise_binary!(name, left, right, {
                [F32, F64] => |a, b| evaluate_pair_in_double(igamma_grad_a, a, b),
            }),
            BinaryOperation::Zeta => dispatch_elementwise_binary!(name, left, right, {
                [F32, F64] => |a, b| evaluate_pair_in_double(zeta, a, b),
            }),
            BinaryOperation::Polygamma => dispatch_elementwise_binary!(name, left, right, {
                [F32, F64] => |a, b| evaluate_pair_in_double(polygamma, a, b),
            }),
        }
    }
}

/// Return the larger value of two floating point numbers, or NaN when either is NaN, as the JAX
/// `max` primitive does. Zeros of different sign are equal, and `max` returns the positive zero.
pub(super) fn select_maximum<T: Float>(left: T, right: T) -> T {
    // The expression uses selects and no branches, so the compiler can vectorize loops over it.
    let larger = if left > right { left } else { right };
    // Equal values differ only in the sign of a zero, so the positive zero is chosen.
    let larger = if left == right && left.is_sign_positive() {
        left
    } else {
        larger
    };
    if left.is_nan() || right.is_nan() {
        T::nan()
    } else {
        larger
    }
}

/// Return the smaller value of two floating point numbers, or NaN when either is NaN, as the JAX
/// `min` primitive does. Zeros of different sign are equal, and `min` returns the negative zero.
pub(super) fn select_minimum<T: Float>(left: T, right: T) -> T {
    let smaller = if left < right { left } else { right };
    // Equal values differ only in the sign of a zero, so the negative zero is chosen.
    let smaller = if left == right && left.is_sign_negative() {
        left
    } else {
        smaller
    };
    if left.is_nan() || right.is_nan() {
        T::nan()
    } else {
        smaller
    }
}

/// Raise a float base to an integer exponent. The exponent is converted to the float type of the
/// base before the power is taken, as XLA does.
fn raise_to_integer_power<T, E>(base: T, exponent: E) -> T
where
    T: Float + 'static,
    E: AsPrimitive<T>,
{
    base.powf(exponent.as_())
}

/// Apply the `pow` primitive with the operands that JAX accepts.
///
/// The base is a float. The exponent is either a float of the same type or an integer of any
/// dtype. Other combinations raise `TypeError`.
fn evaluate_pow<'r>(name: &str, left: &DynValue, right: &DynValue) -> PyResult<DynValue<'r>> {
    match (left, right) {
        (DynValue::C64(base), DynValue::C64(exponent)) => Ok(DynValue::C64(
            broadcast_zip(name, base, exponent, |a, b| a.powc(b))?.into(),
        )),
        (DynValue::C128(base), DynValue::C128(exponent)) => Ok(DynValue::C128(
            broadcast_zip(name, base, exponent, |a, b| a.powc(b))?.into(),
        )),
        _ => evaluate_pow_for_each_dtype!(
            name,
            left,
            right,
            [F32, F64],
            [I8, I16, I32, I64, U8, U16, U32, U64]
        ),
    }
}

/// Match the operands of `pow` on their dtypes. A float base takes an exponent of the same float
/// dtype or of any integer dtype in the second list. Other pairs raise `TypeError`.
macro_rules! evaluate_pow_for_each_dtype {
    ($name:expr, $left:expr, $right:expr, [$($float:ident),+], $integers:tt) => {
        match ($left, $right) {
            $(
                (DynValue::$float(base), DynValue::$float(exponent)) => Ok(DynValue::$float(
                    broadcast_zip($name, base, exponent, |a, b| a.powf(b))?.into(),
                )),
                (DynValue::$float(base), exponent) => {
                    evaluate_pow_with_integer_exponent!(
                        $name, $float, base, exponent, $left, $integers
                    )
                }
            )+
            (left, right) => Err(create_unsupported_dtypes_error($name, left, right)),
        }
    };
}

/// Match an integer exponent of `pow` on its dtype, for a base of the float variant `$float`.
macro_rules! evaluate_pow_with_integer_exponent {
    ($name:expr, $float:ident, $base:expr, $exponent:expr, $left:expr, [$($integer:ident),+]) => {
        match $exponent {
            $(DynValue::$integer(exponent) => Ok(DynValue::$float(
                broadcast_zip($name, $base, exponent, raise_to_integer_power)?.into(),
            )),)+
            right => Err(create_unsupported_dtypes_error($name, $left, right)),
        }
    };
}

use evaluate_pow_for_each_dtype;
use evaluate_pow_with_integer_exponent;

#[cfg(test)]
mod tests {
    //! Tests for the elementwise primitives with two operands.

    use super::{BinaryOperation, DynValue, select_maximum, select_minimum};
    use crate::dtype::assert_value_eq;
    use ndarray::array;
    use pyo3::Python;
    use pyo3::exceptions::PyTypeError;

    /// `select_maximum` and `select_minimum` return NaN for a NaN operand, and they order the
    /// zeros by their sign.
    #[test]
    fn maximum_and_minimum_with_nan_follow_the_jax_rules() {
        assert_eq!(select_maximum(1.0f32, 2.0), 2.0);
        assert_eq!(select_minimum(1.0f64, 2.0), 1.0);
        assert!(select_maximum(f32::NAN, 1.0).is_nan());
        assert!(select_minimum(1.0f64, f64::NAN).is_nan());
        assert!(select_maximum(-0.0f32, 0.0).is_sign_positive());
        assert!(select_maximum(0.0f32, -0.0).is_sign_positive());
        assert!(select_minimum(0.0f64, -0.0).is_sign_negative());
        assert!(select_minimum(-0.0f64, 0.0).is_sign_negative());
    }

    /// The `max` operation returns the larger of each pair of `int64` elements.
    #[test]
    fn max_returns_larger_int64_elements() {
        let left = DynValue::I64(array![1, 5, -3].into_dyn().into());
        let right = DynValue::I64(array![4, 2, -7].into_dyn().into());
        let result = BinaryOperation::Max.evaluate(&left, &right).unwrap();
        assert_value_eq!(result, I64, array![4, 5, -3].into_dyn());
    }

    /// The `max` operation returns NaN for a `float64` pair that contains NaN.
    #[test]
    fn max_propagates_nan_for_float64() {
        let left = DynValue::F64(array![1.0, f64::NAN].into_dyn().into());
        let right = DynValue::F64(array![2.0, 3.0].into_dyn().into());
        let result = BinaryOperation::Max.evaluate(&left, &right).unwrap();
        assert!(matches!(
            &result,
            DynValue::F64(array)
                if array.iter().next() == Some(&2.0)
                    && array.iter().map(|element| element.is_nan()).eq([false, true])
        ));
    }

    /// The operations `Lt`, `Eq`, `And` and `Or` support 64-bit operands, and the comparisons also
    /// support boolean operands.
    #[test]
    fn comparisons_and_bitwise_operations_support_64_bit_operands() {
        let evaluate = |operation: BinaryOperation, left: &DynValue, right: &DynValue| {
            operation.evaluate(left, right).unwrap()
        };
        for (left, right) in [
            (
                DynValue::I64(array![1, 2].into_dyn().into()),
                DynValue::I64(array![2, 2].into_dyn().into()),
            ),
            (
                DynValue::F64(array![1.0, 2.0].into_dyn().into()),
                DynValue::F64(array![2.0, 2.0].into_dyn().into()),
            ),
            (
                DynValue::Bool(array![false, true].into_dyn().into()),
                DynValue::Bool(array![true, true].into_dyn().into()),
            ),
        ] {
            let is_less = evaluate(BinaryOperation::Lt, &left, &right);
            assert_value_eq!(is_less, Bool, array![true, false].into_dyn());
            let is_equal = evaluate(BinaryOperation::Eq, &left, &right);
            assert_value_eq!(is_equal, Bool, array![false, true].into_dyn());
        }
        let left = DynValue::I64(array![6, 1].into_dyn().into());
        let right = DynValue::I64(array![3, 4].into_dyn().into());
        let conjunction = evaluate(BinaryOperation::And, &left, &right);
        assert_value_eq!(conjunction, I64, array![2, 0].into_dyn());
        let disjunction = evaluate(BinaryOperation::Or, &left, &right);
        assert_value_eq!(disjunction, I64, array![7, 5].into_dyn());
    }

    /// The `max` operation returns the logical or of boolean operands, as JAX does.
    #[test]
    fn max_accepts_boolean_operands() {
        let left = DynValue::Bool(array![true, true, false, false].into_dyn().into());
        let right = DynValue::Bool(array![true, false, true, false].into_dyn().into());
        let result = BinaryOperation::Max.evaluate(&left, &right).unwrap();
        assert_value_eq!(result, Bool, array![true, true, true, false].into_dyn());
    }

    /// The `max` operation returns the positive zero for zeros of different sign.
    #[test]
    fn max_prefers_positive_zero() {
        let left = DynValue::F32(array![-0.0, 0.0].into_dyn().into());
        let right = DynValue::F32(array![0.0, -0.0].into_dyn().into());
        let result = BinaryOperation::Max.evaluate(&left, &right).unwrap();
        assert!(matches!(
            &result,
            DynValue::F32(array) if array.iter().all(|element| element.is_sign_positive())
        ));
    }

    /// The `min` operation returns the smaller of each pair of `uint8` elements.
    #[test]
    fn min_returns_smaller_uint8_elements() {
        let left = DynValue::U8(array![1, 5, 255].into_dyn().into());
        let right = DynValue::U8(array![4, 2, 0].into_dyn().into());
        let result = BinaryOperation::Min.evaluate(&left, &right).unwrap();
        assert_value_eq!(result, U8, array![1, 2, 0].into_dyn());
    }

    /// The `min` operation returns NaN for a `float32` pair that contains NaN, and the negative
    /// zero for zeros of different sign.
    #[test]
    fn min_propagates_nan_and_prefers_negative_zero() {
        let left = DynValue::F32(array![f32::NAN, 0.0, -0.0].into_dyn().into());
        let right = DynValue::F32(array![1.0, -0.0, 0.0].into_dyn().into());
        let result = BinaryOperation::Min.evaluate(&left, &right).unwrap();
        assert!(matches!(
            &result,
            DynValue::F32(array)
                if array.iter().next().is_some_and(|element| element.is_nan())
                    && array.iter().skip(1).all(|element| element.is_sign_negative())
        ));
    }

    /// The `min` operation returns the logical and of boolean operands, as JAX does.
    #[test]
    fn min_accepts_boolean_operands() {
        let left = DynValue::Bool(array![true, true, false, false].into_dyn().into());
        let right = DynValue::Bool(array![true, false, true, false].into_dyn().into());
        let result = BinaryOperation::Min.evaluate(&left, &right).unwrap();
        assert_value_eq!(result, Bool, array![true, false, false, false].into_dyn());
    }

    /// The `pow` operation raises a `TypeError` when the base and the exponent are floats of
    /// different types, or when the exponent is a boolean.
    #[test]
    fn pow_rejects_unsupported_operand_dtypes() {
        Python::initialize();
        Python::attach(|py| {
            let base = DynValue::F64(array![2.0].into_dyn().into());
            let float_exponent = DynValue::F32(array![2.0].into_dyn().into());
            let error = BinaryOperation::Pow
                .evaluate(&base, &float_exponent)
                .unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));

            let boolean_exponent = DynValue::Bool(array![true].into_dyn().into());
            let error = BinaryOperation::Pow
                .evaluate(&base, &boolean_exponent)
                .unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));

            let single_base = DynValue::F32(array![2.0].into_dyn().into());
            let double_exponent = DynValue::F64(array![2.0].into_dyn().into());
            let error = BinaryOperation::Pow
                .evaluate(&single_base, &double_exponent)
                .unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));

            let integer_base = DynValue::I32(array![2].into_dyn().into());
            let integer_exponent = DynValue::I32(array![2].into_dyn().into());
            let error = BinaryOperation::Pow
                .evaluate(&integer_base, &integer_exponent)
                .unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }

    /// The `pow` operation raises a `float32` base to an `int8` exponent, after the exponent is
    /// converted to `float32`.
    #[test]
    fn pow_accepts_integer_exponent_of_another_dtype() {
        let base = DynValue::F32(array![2.0, 0.0, -2.0].into_dyn().into());
        let exponent = DynValue::I8(array![3, 0, -1].into_dyn().into());
        let result = BinaryOperation::Pow.evaluate(&base, &exponent).unwrap();
        assert_value_eq!(result, F32, array![8.0, 1.0, -0.5].into_dyn());
    }

    /// The `shift_left` operation raises a `TypeError` for float operands.
    #[test]
    fn shift_left_rejects_float_operands() {
        Python::initialize();
        Python::attach(|py| {
            let left = DynValue::F32(array![1.0].into_dyn().into());
            let right = DynValue::F32(array![1.0].into_dyn().into());
            let error = BinaryOperation::ShiftLeft
                .evaluate(&left, &right)
                .unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }

    /// The `xor` operation raises a `TypeError` for float operands.
    #[test]
    fn xor_rejects_float_operands() {
        Python::initialize();
        Python::attach(|py| {
            let left = DynValue::F64(array![1.0].into_dyn().into());
            let right = DynValue::F64(array![1.0].into_dyn().into());
            let error = BinaryOperation::Xor.evaluate(&left, &right).unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }

    /// The `nextafter` operation raises a `TypeError` for integer operands.
    #[test]
    fn next_after_rejects_integer_operands() {
        Python::initialize();
        Python::attach(|py| {
            let left = DynValue::I32(array![1].into_dyn().into());
            let right = DynValue::I32(array![2].into_dyn().into());
            let error = BinaryOperation::NextAfter
                .evaluate(&left, &right)
                .unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }

    /// The `ne` operation returns true for NaN compared with NaN.
    #[test]
    fn ne_is_true_for_nan() {
        let left = DynValue::F32(array![f32::NAN, 1.0].into_dyn().into());
        let right = DynValue::F32(array![f32::NAN, 1.0].into_dyn().into());
        let result = BinaryOperation::Ne.evaluate(&left, &right).unwrap();
        assert_value_eq!(result, Bool, array![true, false].into_dyn());
    }

    /// The `complex` operation raises a `TypeError` for operands that are not two floats of the
    /// same width.
    #[test]
    fn complex_rejects_mixed_operands() {
        Python::initialize();
        Python::attach(|py| {
            let left = DynValue::F32(array![1.0f32].into_dyn().into());
            let right = DynValue::F64(array![1.0f64].into_dyn().into());
            let error = BinaryOperation::Complex
                .evaluate(&left, &right)
                .unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }
}
