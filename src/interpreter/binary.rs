use enum_dispatch::enum_dispatch;
use pyo3::{PyErr, PyResult};

use crate::dtype::{DynValue, dispatch_binary_numeric};
use crate::jaxpr::binary::{AddPrimitive, BinaryJaxprEqn, MulPrimitive};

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

impl EvalBinaryJaxprPrimitive for MulPrimitive {
    fn eval_primitive<'r>(&self, lhs: &DynValue, rhs: &DynValue) -> PyResult<DynValue<'r>> {
        dispatch_binary_numeric!(MulPrimitive::NAME, lhs, rhs, |lhs_array, rhs_array| {
            lhs_array * rhs_array
        })
    }
}
