//! The `convert_element_type` primitive, which casts an array to another dtype.
//!
//! This primitive is separate from the other primitives with one operand, because its parameter
//! selects the output dtype. The other parameters, `weak_type` and `sharding`, do not change the
//! values of the result and are ignored.

use pyo3::{PyResult, prelude::*, types::PyDict};

use crate::dtype::{DType, DynValue};
use crate::parse::parse_parameter;

/// The `convert_element_type` primitive with its target dtype.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvertElementType {
    /// The dtype of the result.
    pub new_dtype: DType,
}

/// Cast a numeric array to the target dtype. `zero` is the zero value of the source type, so that
/// a cast to boolean can compare each element with it.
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

impl ConvertElementType {
    /// Read the target dtype from the `new_dtype` parameter.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        Ok(ConvertElementType {
            new_dtype: parse_parameter(parameters, "new_dtype")?,
        })
    }

    /// Cast each element of `value` to the target dtype.
    pub fn evaluate<'r>(self, value: &DynValue) -> DynValue<'r> {
        let target = self.new_dtype;
        match value {
            // Rust cannot cast a boolean to a float directly, so the value is cast to an
            // integer first. A boolean becomes 0 or 1.
            DynValue::Bool(array) => match target {
                DType::Bool => DynValue::Bool(array.to_owned().into()),
                DType::I32 => DynValue::I32(array.mapv(|element| element as i32).into()),
                DType::I64 => DynValue::I64(array.mapv(|element| element as i64).into()),
                DType::F32 => DynValue::F32(array.mapv(|element| element as i32 as f32).into()),
                DType::F64 => DynValue::F64(array.mapv(|element| element as i32 as f64).into()),
            },
            DynValue::I32(array) => convert_from_numeric!(array, target, 0i32),
            DynValue::I64(array) => convert_from_numeric!(array, target, 0i64),
            DynValue::F32(array) => convert_from_numeric!(array, target, 0.0f32),
            DynValue::F64(array) => convert_from_numeric!(array, target, 0.0f64),
        }
    }
}
