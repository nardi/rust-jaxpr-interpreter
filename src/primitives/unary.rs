//! The elementwise primitives with one operand, such as `sin` and `neg`.
//!
//! These primitives keep the shape of the operand. Most also keep the dtype, and `is_finite`
//! returns a boolean array. The cast `convert_element_type` is in `conversion`, because its
//! parameter selects the output dtype.

use pyo3::{
    PyResult,
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::PyDict,
};

use crate::dtype::{DynValue, dispatch_unary_float, dispatch_unary_numeric};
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
            UnaryOperation::Sin => dispatch_unary_float!(name, value, |array| array.sin()),
            UnaryOperation::Tanh => dispatch_unary_float!(name, value, |array| array.tanh()),
            UnaryOperation::Sinh => dispatch_unary_float!(name, value, |array| array.sinh()),
            UnaryOperation::Exp => dispatch_unary_float!(name, value, |array| array.exp()),
            UnaryOperation::Log => dispatch_unary_float!(name, value, |array| array.ln()),
            UnaryOperation::Sqrt => dispatch_unary_float!(name, value, |array| array.sqrt()),
            UnaryOperation::Abs => {
                dispatch_unary_numeric!(name, value, |array| array.mapv(|element| element.abs()))
            }
            UnaryOperation::Neg => {
                dispatch_unary_numeric!(name, value, |array| array.mapv(|element| -element))
            }
            // `copy` returns the value unchanged for every dtype.
            UnaryOperation::Copy => Ok(value.view().into_owned()),
            UnaryOperation::Not => evaluate_not(value),
            UnaryOperation::IsFinite => evaluate_is_finite(value),
        }
    }
}

/// Raise each element to an integer power.
///
/// An integer array can only be raised to a nonnegative power, because a negative power does not
/// have an integer result.
fn evaluate_integer_pow<'r>(exponent: i32, value: &DynValue) -> PyResult<DynValue<'r>> {
    let nonnegative_exponent = || {
        u32::try_from(exponent).map_err(|_| {
            PyValueError::new_err(format!(
                "The primitive `integer_pow` with the negative exponent {exponent} is not \
                 supported for integer dtypes."
            ))
        })
    };
    match value {
        DynValue::F32(array) => Ok(DynValue::F32(array.powi(exponent).into())),
        DynValue::F64(array) => Ok(DynValue::F64(array.powi(exponent).into())),
        DynValue::I32(array) => {
            let exponent = nonnegative_exponent()?;
            Ok(DynValue::I32(
                array.mapv(|element| element.pow(exponent)).into(),
            ))
        }
        DynValue::I64(array) => {
            let exponent = nonnegative_exponent()?;
            Ok(DynValue::I64(
                array.mapv(|element| element.pow(exponent)).into(),
            ))
        }
        other => Err(create_unsupported_dtype_error("integer_pow", other)),
    }
}

/// Compute the logical not of a boolean array or the bitwise not of an integer array, as the JAX
/// `not` primitive does. The Rust `!` operator has the same meaning for both types.
fn evaluate_not<'r>(value: &DynValue) -> PyResult<DynValue<'r>> {
    match value {
        DynValue::Bool(array) => Ok(DynValue::Bool(array.mapv(|element| !element).into())),
        DynValue::I32(array) => Ok(DynValue::I32(array.mapv(|element| !element).into())),
        DynValue::I64(array) => Ok(DynValue::I64(array.mapv(|element| !element).into())),
        other => Err(create_unsupported_dtype_error("not", other)),
    }
}

/// Test each element of a floating point array for a finite value.
fn evaluate_is_finite<'r>(value: &DynValue) -> PyResult<DynValue<'r>> {
    match value {
        DynValue::F32(array) => Ok(DynValue::Bool(
            array.mapv(|element| element.is_finite()).into(),
        )),
        DynValue::F64(array) => Ok(DynValue::Bool(
            array.mapv(|element| element.is_finite()).into(),
        )),
        other => Err(create_unsupported_dtype_error("is_finite", other)),
    }
}

/// Create the error for a primitive that does not support the dtype of its operand.
fn create_unsupported_dtype_error(primitive_name: &str, value: &DynValue) -> PyErr {
    PyTypeError::new_err(format!(
        "The primitive `{}` is not supported for dtype `{}`.",
        primitive_name,
        value.dtype().name()
    ))
}
