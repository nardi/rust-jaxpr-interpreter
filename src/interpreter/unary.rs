use enum_dispatch::enum_dispatch;
use pyo3::{
    PyErr, PyResult,
    exceptions::{PyTypeError, PyValueError},
};

use crate::dtype::{DynValue, dispatch_unary_float};
use crate::jaxpr::unary::{IntegerPowPrimitive, SinPrimitive, UnaryJaxprEqn};

use super::{EvalJaxprEqn, Interpreter};

#[enum_dispatch(UnaryJaxprPrimitive)]
pub trait EvalUnaryJaxprPrimitive {
    /// Evaluate the primitive on a single input value, producing an owned output value. The
    /// output lifetime is generic because the output owns its data and `DynValue` is invariant
    /// over its lifetime parameter.
    fn eval_primitive<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>>;
}

impl<'py> EvalJaxprEqn<'py> for UnaryJaxprEqn<'py> {
    fn eval_eqn(&'py self, interpreter: &mut Interpreter<'py>) -> Result<(), PyErr> {
        let output_value = {
            let input_value = interpreter.read_or_resolve_one(&self.invars[0])?;
            self.primitive.eval_primitive(&input_value)?
        };
        interpreter.write_one(&self.outvars[0], output_value);
        Ok(())
    }
}

impl IntegerPowPrimitive {
    /// Integer arrays can only be raised to nonnegative powers, since negative powers do not
    /// produce integer results. Returns the exponent as an unsigned integer, or an error if it
    /// is negative.
    fn nonnegative_exponent(&self) -> PyResult<u32> {
        u32::try_from(self.y).map_err(|_| {
            PyValueError::new_err(format!(
                "Primitive `{}` with negative exponent {} is not supported for integer dtypes",
                IntegerPowPrimitive::NAME,
                self.y
            ))
        })
    }
}

impl EvalUnaryJaxprPrimitive for IntegerPowPrimitive {
    fn eval_primitive<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        match value {
            DynValue::F32(array) => Ok(DynValue::F32(array.powi(self.y).into())),
            DynValue::F64(array) => Ok(DynValue::F64(array.powi(self.y).into())),
            DynValue::I32(array) => {
                let exponent = self.nonnegative_exponent()?;
                Ok(DynValue::I32(
                    array.mapv(|element| element.pow(exponent)).into(),
                ))
            }
            DynValue::I64(array) => {
                let exponent = self.nonnegative_exponent()?;
                Ok(DynValue::I64(
                    array.mapv(|element| element.pow(exponent)).into(),
                ))
            }
            other => Err(PyTypeError::new_err(format!(
                "Primitive `{}` is not supported for dtype `{}`",
                IntegerPowPrimitive::NAME,
                other.dtype().name()
            ))),
        }
    }
}

impl EvalUnaryJaxprPrimitive for SinPrimitive {
    fn eval_primitive<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        dispatch_unary_float!(SinPrimitive::NAME, value, |array| array.sin())
    }
}
