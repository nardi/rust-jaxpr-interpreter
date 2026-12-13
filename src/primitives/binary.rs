//! The elementwise primitives with two operands, such as `add` and `lt`.
//!
//! The operands are broadcast like NumPy arrays. Both operands always have the same dtype,
//! because JAX inserts `convert_element_type` equations during tracing.

use pyo3::PyResult;

use super::arithmetic::XlaArithmetic;
use crate::dtype::{DynValue, dispatch_elementwise_binary, dispatch_elementwise_binary_into};

/// An elementwise primitive with two operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOperation {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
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
            "rem" => Some(BinaryOperation::Rem),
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
            BinaryOperation::Rem => "rem",
            BinaryOperation::Max => "max",
            BinaryOperation::Lt => "lt",
            BinaryOperation::Eq => "eq",
            BinaryOperation::And => "and",
            BinaryOperation::Or => "or",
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
                [I8, I16, I32, I64, U8, U16, U32, U64, F32, F64] => |a, b| a.xla_add(b),
            }),
            BinaryOperation::Sub => dispatch_elementwise_binary!(name, left, right, {
                [I8, I16, I32, I64, U8, U16, U32, U64, F32, F64] => |a, b| a.xla_sub(b),
            }),
            BinaryOperation::Mul => dispatch_elementwise_binary!(name, left, right, {
                [I8, I16, I32, I64, U8, U16, U32, U64, F32, F64] => |a, b| a.xla_mul(b),
            }),
            BinaryOperation::Div => dispatch_elementwise_binary!(name, left, right, {
                [I8, I16, I32, I64, U8, U16, U32, U64, F32, F64] => |a, b| a.xla_div(b),
            }),
            BinaryOperation::Rem => dispatch_elementwise_binary!(name, left, right, {
                [I8, I16, I32, I64, U8, U16, U32, U64, F32, F64] => |a, b| a.xla_rem(b),
            }),
            BinaryOperation::Max => dispatch_elementwise_binary!(name, left, right, {
                [I8, I16, I32, I64, U8, U16, U32, U64] => |a, b| a.max(b),
                [F32, F64] => |a, b| select_maximum(a, b),
            }),
            BinaryOperation::Lt => dispatch_elementwise_binary_into!(name, left, right, Bool, {
                [Bool, I8, I16, I32, I64, U8, U16, U32, U64, F32, F64] => |a, b| a < b,
            }),
            BinaryOperation::Eq => dispatch_elementwise_binary_into!(name, left, right, Bool, {
                [Bool, I8, I16, I32, I64, U8, U16, U32, U64, F32, F64] => |a, b| a == b,
            }),
            // The Rust `&` and `|` operators are logical on booleans and bitwise on integers, as
            // the JAX `and` and `or` primitives are.
            BinaryOperation::And => dispatch_elementwise_binary!(name, left, right, {
                [Bool, I8, I16, I32, I64, U8, U16, U32, U64] => |a, b| a & b,
            }),
            BinaryOperation::Or => dispatch_elementwise_binary!(name, left, right, {
                [Bool, I8, I16, I32, I64, U8, U16, U32, U64] => |a, b| a | b,
            }),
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

#[cfg(test)]
mod tests {
    //! Tests for the elementwise primitives with two operands.

    use super::*;
    use crate::dtype::assert_value_eq;
    use ndarray::array;
    use pyo3::Python;
    use pyo3::exceptions::PyTypeError;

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
