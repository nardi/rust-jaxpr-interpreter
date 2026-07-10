use enum_dispatch::enum_dispatch;
use pyo3::{
    PyErr, PyResult,
    exceptions::{PyTypeError, PyValueError},
};

use crate::dtype::{
    DType, DynValue, broadcast_in_dim, dispatch_all, dispatch_unary_float, dispatch_unary_numeric,
    reduce_axes,
};
use crate::jaxpr::unary::{
    AbsPrimitive, BroadcastInDimPrimitive, ConvertElementTypePrimitive, CopyPrimitive, ExpPrimitive,
    IntegerPowPrimitive, IsFinitePrimitive, LogPrimitive, NegPrimitive, NotPrimitive,
    ReduceAndPrimitive, ReduceMaxPrimitive, ReduceSumPrimitive, SinPrimitive, SinhPrimitive,
    SqrtPrimitive, TanhPrimitive, UnaryJaxprEqn,
};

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

/// Cast a numeric source array to every possible target dtype. The zero value of the source type
/// is supplied so that a conversion to boolean can compare each element against it.
macro_rules! convert_from_numeric {
    ($array:expr, $target:expr, $zero:expr) => {
        match $target {
            DType::Bool => DynValue::Bool($array.mapv(|element| element != $zero).into()),
            DType::I32 => DynValue::I32($array.mapv(|element| element as i32).into()),
            DType::I64 => DynValue::I64($array.mapv(|element| element as i64).into()),
            DType::F32 => DynValue::F32($array.mapv(|element| element as f32).into()),
            DType::F64 => DynValue::F64($array.mapv(|element| element as f64).into()),
        }
    };
}

impl EvalUnaryJaxprPrimitive for ConvertElementTypePrimitive {
    fn eval_primitive<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        let target = self.new_dtype;
        let result = match value {
            // A boolean source cannot be cast to a float directly in Rust, so we route the
            // conversion through an integer. Casting a boolean to an integer yields 0 or 1.
            DynValue::Bool(array) => match target {
                DType::Bool => DynValue::Bool(array.mapv(|element| element).into()),
                DType::I32 => DynValue::I32(array.mapv(|element| element as i32).into()),
                DType::I64 => DynValue::I64(array.mapv(|element| element as i64).into()),
                DType::F32 => DynValue::F32(array.mapv(|element| element as i32 as f32).into()),
                DType::F64 => DynValue::F64(array.mapv(|element| element as i32 as f64).into()),
            },
            DynValue::I32(array) => convert_from_numeric!(array, target, 0i32),
            DynValue::I64(array) => convert_from_numeric!(array, target, 0i64),
            DynValue::F32(array) => convert_from_numeric!(array, target, 0.0f32),
            DynValue::F64(array) => convert_from_numeric!(array, target, 0.0f64),
        };
        Ok(result)
    }
}

impl EvalUnaryJaxprPrimitive for ReduceSumPrimitive {
    fn eval_primitive<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        match value {
            DynValue::I32(array) => Ok(DynValue::I32(
                reduce_axes(array, &self.axes, 0, |a, b| a + b).into(),
            )),
            DynValue::I64(array) => Ok(DynValue::I64(
                reduce_axes(array, &self.axes, 0, |a, b| a + b).into(),
            )),
            DynValue::F32(array) => Ok(DynValue::F32(
                reduce_axes(array, &self.axes, 0.0, |a, b| a + b).into(),
            )),
            DynValue::F64(array) => Ok(DynValue::F64(
                reduce_axes(array, &self.axes, 0.0, |a, b| a + b).into(),
            )),
            other => Err(PyTypeError::new_err(format!(
                "Primitive `{}` is not supported for dtype `{}`",
                ReduceSumPrimitive::NAME,
                other.dtype().name()
            ))),
        }
    }
}

impl EvalUnaryJaxprPrimitive for ReduceMaxPrimitive {
    fn eval_primitive<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        // Floating point maxima propagate NaN and start from negative infinity, integer maxima use
        // ordinary ordering and start from the smallest representable value.
        match value {
            DynValue::I32(array) => Ok(DynValue::I32(
                reduce_axes(array, &self.axes, i32::MIN, |a, b| a.max(b)).into(),
            )),
            DynValue::I64(array) => Ok(DynValue::I64(
                reduce_axes(array, &self.axes, i64::MIN, |a, b| a.max(b)).into(),
            )),
            DynValue::F32(array) => Ok(DynValue::F32(
                reduce_axes(array, &self.axes, f32::NEG_INFINITY, |a, b| {
                    if a >= b {
                        a
                    } else if a < b {
                        b
                    } else {
                        f32::NAN
                    }
                })
                .into(),
            )),
            DynValue::F64(array) => Ok(DynValue::F64(
                reduce_axes(array, &self.axes, f64::NEG_INFINITY, |a, b| {
                    if a >= b {
                        a
                    } else if a < b {
                        b
                    } else {
                        f64::NAN
                    }
                })
                .into(),
            )),
            other => Err(PyTypeError::new_err(format!(
                "Primitive `{}` is not supported for dtype `{}`",
                ReduceMaxPrimitive::NAME,
                other.dtype().name()
            ))),
        }
    }
}

impl EvalUnaryJaxprPrimitive for ReduceAndPrimitive {
    fn eval_primitive<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        match value {
            DynValue::Bool(array) => Ok(DynValue::Bool(
                reduce_axes(array, &self.axes, true, |a, b| a && b).into(),
            )),
            other => Err(PyTypeError::new_err(format!(
                "Primitive `{}` is not supported for dtype `{}`",
                ReduceAndPrimitive::NAME,
                other.dtype().name()
            ))),
        }
    }
}

impl EvalUnaryJaxprPrimitive for BroadcastInDimPrimitive {
    fn eval_primitive<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        dispatch_all!(value, |array| broadcast_in_dim(
            array,
            &self.shape,
            &self.broadcast_dimensions
        ))
    }
}

impl EvalUnaryJaxprPrimitive for SinPrimitive {
    fn eval_primitive<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        dispatch_unary_float!(SinPrimitive::NAME, value, |array| array.sin())
    }
}

impl EvalUnaryJaxprPrimitive for TanhPrimitive {
    fn eval_primitive<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        dispatch_unary_float!(TanhPrimitive::NAME, value, |array| array.tanh())
    }
}

impl EvalUnaryJaxprPrimitive for SinhPrimitive {
    fn eval_primitive<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        dispatch_unary_float!(SinhPrimitive::NAME, value, |array| array.sinh())
    }
}

impl EvalUnaryJaxprPrimitive for ExpPrimitive {
    fn eval_primitive<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        dispatch_unary_float!(ExpPrimitive::NAME, value, |array| array.exp())
    }
}

impl EvalUnaryJaxprPrimitive for LogPrimitive {
    fn eval_primitive<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        dispatch_unary_float!(LogPrimitive::NAME, value, |array| array.ln())
    }
}

impl EvalUnaryJaxprPrimitive for SqrtPrimitive {
    fn eval_primitive<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        dispatch_unary_float!(SqrtPrimitive::NAME, value, |array| array.sqrt())
    }
}

impl EvalUnaryJaxprPrimitive for AbsPrimitive {
    fn eval_primitive<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        dispatch_unary_numeric!(AbsPrimitive::NAME, value, |array| array
            .mapv(|element| element.abs()))
    }
}

impl EvalUnaryJaxprPrimitive for NegPrimitive {
    fn eval_primitive<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        dispatch_unary_numeric!(NegPrimitive::NAME, value, |array| array
            .mapv(|element| -element))
    }
}

impl EvalUnaryJaxprPrimitive for CopyPrimitive {
    fn eval_primitive<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        // `copy` preserves the value unchanged for every dtype. We return an owned copy of the
        // input.
        Ok(value.view().into_owned())
    }
}

impl EvalUnaryJaxprPrimitive for NotPrimitive {
    fn eval_primitive<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        // For booleans this is a logical not, for integers a bitwise not, matching the behaviour
        // of the JAX `not` primitive. Rust's `!` operator does the right thing for both.
        match value {
            DynValue::Bool(array) => Ok(DynValue::Bool(array.mapv(|element| !element).into())),
            DynValue::I32(array) => Ok(DynValue::I32(array.mapv(|element| !element).into())),
            DynValue::I64(array) => Ok(DynValue::I64(array.mapv(|element| !element).into())),
            other => Err(PyTypeError::new_err(format!(
                "Primitive `{}` is not supported for dtype `{}`",
                NotPrimitive::NAME,
                other.dtype().name()
            ))),
        }
    }
}

impl EvalUnaryJaxprPrimitive for IsFinitePrimitive {
    fn eval_primitive<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        // `is_finite` takes a floating point array and produces a boolean array.
        match value {
            DynValue::F32(array) => {
                Ok(DynValue::Bool(array.mapv(|element| element.is_finite()).into()))
            }
            DynValue::F64(array) => {
                Ok(DynValue::Bool(array.mapv(|element| element.is_finite()).into()))
            }
            other => Err(PyTypeError::new_err(format!(
                "Primitive `{}` is not supported for dtype `{}`",
                IsFinitePrimitive::NAME,
                other.dtype().name()
            ))),
        }
    }
}
