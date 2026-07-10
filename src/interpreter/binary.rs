use enum_dispatch::enum_dispatch;
use pyo3::{PyErr, PyResult, exceptions::PyTypeError};

use crate::dtype::{
    DynValue, broadcast_zip, dispatch_binary_bool_int, dispatch_binary_compare,
    dispatch_binary_numeric,
};
use crate::jaxpr::binary::{
    AddPrimitive, AndPrimitive, BinaryJaxprEqn, DivPrimitive, EqPrimitive, LtPrimitive,
    MaxPrimitive, MulPrimitive, OrPrimitive, SubPrimitive,
};

use super::{EvalJaxprEqn, Interpreter};

#[enum_dispatch(BinaryJaxprPrimitive)]
pub trait EvalBinaryJaxprPrimitive {
    /// Evaluate the primitive on two input values, producing an owned output value. The output
    /// lifetime is generic because the output owns its data and `DynValue` is invariant over its
    /// lifetime parameter.
    fn eval_primitive<'r>(&self, lhs: &DynValue, rhs: &DynValue) -> PyResult<DynValue<'r>>;
}

impl<'py> EvalJaxprEqn<'py> for BinaryJaxprEqn<'py> {
    fn eval_eqn(&'py self, interpreter: &mut Interpreter<'py>) -> Result<(), PyErr> {
        let output_value = {
            let input_values = interpreter.read_or_resolve(&self.invars)?;
            self.primitive
                .eval_primitive(&input_values[0], &input_values[1])?
        };
        interpreter.write_one(&self.outvars[0], output_value);
        Ok(())
    }
}

impl EvalBinaryJaxprPrimitive for AddPrimitive {
    fn eval_primitive<'r>(&self, lhs: &DynValue, rhs: &DynValue) -> PyResult<DynValue<'r>> {
        dispatch_binary_numeric!(AddPrimitive::NAME, lhs, rhs, |lhs_array, rhs_array| {
            lhs_array + rhs_array
        })
    }
}

impl EvalBinaryJaxprPrimitive for SubPrimitive {
    fn eval_primitive<'r>(&self, lhs: &DynValue, rhs: &DynValue) -> PyResult<DynValue<'r>> {
        dispatch_binary_numeric!(SubPrimitive::NAME, lhs, rhs, |lhs_array, rhs_array| {
            lhs_array - rhs_array
        })
    }
}

impl EvalBinaryJaxprPrimitive for MulPrimitive {
    fn eval_primitive<'r>(&self, lhs: &DynValue, rhs: &DynValue) -> PyResult<DynValue<'r>> {
        dispatch_binary_numeric!(MulPrimitive::NAME, lhs, rhs, |lhs_array, rhs_array| {
            lhs_array * rhs_array
        })
    }
}

impl EvalBinaryJaxprPrimitive for DivPrimitive {
    fn eval_primitive<'r>(&self, lhs: &DynValue, rhs: &DynValue) -> PyResult<DynValue<'r>> {
        // For integer dtypes this truncates toward zero, matching XLA integer division.
        dispatch_binary_numeric!(DivPrimitive::NAME, lhs, rhs, |lhs_array, rhs_array| {
            lhs_array / rhs_array
        })
    }
}

impl EvalBinaryJaxprPrimitive for MaxPrimitive {
    fn eval_primitive<'r>(&self, lhs: &DynValue, rhs: &DynValue) -> PyResult<DynValue<'r>> {
        // Integer maxima use ordinary ordering, while floating point maxima propagate NaN to
        // match the JAX `max` primitive. `a >= b` and `a < b` are both false when either operand
        // is NaN, so the final branch yields NaN in that case.
        match (lhs, rhs) {
            (DynValue::I32(lhs), DynValue::I32(rhs)) => Ok(DynValue::I32(
                broadcast_zip(MaxPrimitive::NAME, lhs, rhs, |a, b| a.max(b))?.into(),
            )),
            (DynValue::I64(lhs), DynValue::I64(rhs)) => Ok(DynValue::I64(
                broadcast_zip(MaxPrimitive::NAME, lhs, rhs, |a, b| a.max(b))?.into(),
            )),
            (DynValue::F32(lhs), DynValue::F32(rhs)) => Ok(DynValue::F32(
                broadcast_zip(MaxPrimitive::NAME, lhs, rhs, |a, b| {
                    if a >= b {
                        a
                    } else if a < b {
                        b
                    } else {
                        f32::NAN
                    }
                })?
                .into(),
            )),
            (DynValue::F64(lhs), DynValue::F64(rhs)) => Ok(DynValue::F64(
                broadcast_zip(MaxPrimitive::NAME, lhs, rhs, |a, b| {
                    if a >= b {
                        a
                    } else if a < b {
                        b
                    } else {
                        f64::NAN
                    }
                })?
                .into(),
            )),
            (lhs_other, rhs_other) => Err(PyTypeError::new_err(format!(
                "Primitive `{}` is not supported for dtypes `{}` and `{}`",
                MaxPrimitive::NAME,
                lhs_other.dtype().name(),
                rhs_other.dtype().name()
            ))),
        }
    }
}

impl EvalBinaryJaxprPrimitive for LtPrimitive {
    fn eval_primitive<'r>(&self, lhs: &DynValue, rhs: &DynValue) -> PyResult<DynValue<'r>> {
        dispatch_binary_compare!(LtPrimitive::NAME, lhs, rhs, |lhs_element, rhs_element| {
            lhs_element < rhs_element
        })
    }
}

impl EvalBinaryJaxprPrimitive for EqPrimitive {
    fn eval_primitive<'r>(&self, lhs: &DynValue, rhs: &DynValue) -> PyResult<DynValue<'r>> {
        dispatch_binary_compare!(EqPrimitive::NAME, lhs, rhs, |lhs_element, rhs_element| {
            lhs_element == rhs_element
        })
    }
}

impl EvalBinaryJaxprPrimitive for AndPrimitive {
    fn eval_primitive<'r>(&self, lhs: &DynValue, rhs: &DynValue) -> PyResult<DynValue<'r>> {
        dispatch_binary_bool_int!(AndPrimitive::NAME, lhs, rhs, |lhs_element, rhs_element| {
            lhs_element & rhs_element
        })
    }
}

impl EvalBinaryJaxprPrimitive for OrPrimitive {
    fn eval_primitive<'r>(&self, lhs: &DynValue, rhs: &DynValue) -> PyResult<DynValue<'r>> {
        dispatch_binary_bool_int!(OrPrimitive::NAME, lhs, rhs, |lhs_element, rhs_element| {
            lhs_element | rhs_element
        })
    }
}
