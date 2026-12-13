//! The elementwise primitives with two operands, such as `add` and `lt`.
//!
//! The operands are broadcast like NumPy arrays. Both operands always have the same dtype,
//! because JAX inserts `convert_element_type` equations during tracing.

use pyo3::{PyResult, exceptions::PyTypeError};

use crate::dtype::{
    DynValue, broadcast_zip, dispatch_binary_bool_int, dispatch_binary_compare,
    dispatch_binary_numeric,
};

/// An elementwise primitive with two operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOperation {
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Lt,
    Eq,
    And,
    Or,
}

impl BinaryOperation {
    /// Map a primitive name to an operation, or return `None` for a name of another family.
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "add" => Some(BinaryOperation::Add),
            "sub" => Some(BinaryOperation::Sub),
            "mul" => Some(BinaryOperation::Mul),
            "div" => Some(BinaryOperation::Div),
            "max" => Some(BinaryOperation::Max),
            "lt" => Some(BinaryOperation::Lt),
            "eq" => Some(BinaryOperation::Eq),
            "and" => Some(BinaryOperation::And),
            "or" => Some(BinaryOperation::Or),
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
            BinaryOperation::Max => "max",
            BinaryOperation::Lt => "lt",
            BinaryOperation::Eq => "eq",
            BinaryOperation::And => "and",
            BinaryOperation::Or => "or",
        }
    }

    /// Apply the operation to each pair of broadcast elements and return the owned result.
    // The comparison macros also create the boolean case, where `a < b` is the intended order
    // `false < true`.
    #[allow(clippy::bool_comparison)]
    pub fn evaluate<'r>(self, left: &DynValue, right: &DynValue) -> PyResult<DynValue<'r>> {
        let name = self.name();
        match self {
            BinaryOperation::Add => {
                dispatch_binary_numeric!(name, left, right, |left_array, right_array| left_array
                    + right_array)
            }
            BinaryOperation::Sub => {
                dispatch_binary_numeric!(name, left, right, |left_array, right_array| left_array
                    - right_array)
            }
            BinaryOperation::Mul => {
                dispatch_binary_numeric!(name, left, right, |left_array, right_array| left_array
                    * right_array)
            }
            // For integer dtypes this rounds toward zero, as XLA integer division does.
            BinaryOperation::Div => {
                dispatch_binary_numeric!(name, left, right, |left_array, right_array| left_array
                    / right_array)
            }
            BinaryOperation::Max => evaluate_max(left, right),
            BinaryOperation::Lt => {
                dispatch_binary_compare!(name, left, right, |left_element, right_element| {
                    left_element < right_element
                })
            }
            BinaryOperation::Eq => {
                dispatch_binary_compare!(name, left, right, |left_element, right_element| {
                    left_element == right_element
                })
            }
            BinaryOperation::And => {
                dispatch_binary_bool_int!(name, left, right, |left_element, right_element| {
                    left_element & right_element
                })
            }
            BinaryOperation::Or => {
                dispatch_binary_bool_int!(name, left, right, |left_element, right_element| {
                    left_element | right_element
                })
            }
        }
    }
}

/// Return the larger value of two floating point numbers, or NaN when either is NaN, as the JAX
/// `max` primitive does. Both `a >= b` and `a < b` are false when an operand is NaN.
pub(super) fn select_maximum<T: num_traits::Float>(left: T, right: T) -> T {
    if left >= right {
        left
    } else if left < right {
        right
    } else {
        T::nan()
    }
}

/// Compute the elementwise maximum. Integers use the usual order, and floating point maxima
/// propagate NaN.
fn evaluate_max<'r>(left: &DynValue, right: &DynValue) -> PyResult<DynValue<'r>> {
    let name = "max";
    match (left, right) {
        (DynValue::I32(left), DynValue::I32(right)) => Ok(DynValue::I32(
            broadcast_zip(name, left, right, |a, b| a.max(b))?.into(),
        )),
        (DynValue::I64(left), DynValue::I64(right)) => Ok(DynValue::I64(
            broadcast_zip(name, left, right, |a, b| a.max(b))?.into(),
        )),
        (DynValue::F32(left), DynValue::F32(right)) => Ok(DynValue::F32(
            broadcast_zip(name, left, right, select_maximum)?.into(),
        )),
        (DynValue::F64(left), DynValue::F64(right)) => Ok(DynValue::F64(
            broadcast_zip(name, left, right, select_maximum)?.into(),
        )),
        (left_other, right_other) => Err(PyTypeError::new_err(format!(
            "The primitive `{}` is not supported for dtypes `{}` and `{}`.",
            name,
            left_other.dtype().name(),
            right_other.dtype().name()
        ))),
    }
}

#[cfg(test)]
mod tests {
    //! Tests for the elementwise primitives with two operands.

    use super::*;
    use crate::dtype::assert_value_eq;
    use ndarray::array;
    use pyo3::Python;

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

    /// The `max` operation raises a `TypeError` for boolean operands.
    #[test]
    fn max_rejects_boolean_operands() {
        Python::initialize();
        Python::attach(|py| {
            let left = DynValue::Bool(array![true].into_dyn().into());
            let right = DynValue::Bool(array![false].into_dyn().into());
            let error = BinaryOperation::Max.evaluate(&left, &right).unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }
}
