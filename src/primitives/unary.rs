//! The elementwise primitives with one operand, such as `sin` and `neg`.
//!
//! These primitives keep the shape of the operand. Most also keep the dtype, and `is_finite`
//! returns a boolean array. The cast `convert_element_type` is in `conversion`, because its
//! parameter selects the output dtype.

use pyo3::{PyResult, exceptions::PyValueError, prelude::*, types::PyDict};

use super::arithmetic::XlaArithmetic;
use crate::dtype::{DynValue, dispatch_elementwise_unary, dispatch_elementwise_unary_into};
use crate::parse::parse_parameter;

/// An elementwise primitive with one operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOperation {
    IntegerPow { exponent: i32 },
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
        }
    }

    /// Apply the operation to each element of `value` and return the owned result.
    pub fn evaluate<'r>(self, value: &DynValue) -> PyResult<DynValue<'r>> {
        let name = self.name();
        match self {
            UnaryOperation::IntegerPow { exponent } => evaluate_integer_pow(exponent, value),
            UnaryOperation::Sin => {
                dispatch_elementwise_unary!(name, value, { [F32, F64] => |element| element.sin() })
            }
            UnaryOperation::Tanh => {
                dispatch_elementwise_unary!(name, value, { [F32, F64] => |element| element.tanh() })
            }
            UnaryOperation::Sinh => {
                dispatch_elementwise_unary!(name, value, { [F32, F64] => |element| element.sinh() })
            }
            UnaryOperation::Exp => {
                dispatch_elementwise_unary!(name, value, { [F32, F64] => |element| element.exp() })
            }
            UnaryOperation::Log => {
                dispatch_elementwise_unary!(name, value, { [F32, F64] => |element| element.ln() })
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
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::assert_value_eq;
    use ndarray::array;
    use pyo3::exceptions::PyTypeError;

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
}
