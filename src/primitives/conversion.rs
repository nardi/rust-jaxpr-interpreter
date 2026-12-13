//! The `convert_element_type` primitive, which casts an array to another dtype.
//!
//! This primitive is separate from the other primitives with one operand, because its parameter
//! selects the output dtype. The other parameters, `weak_type` and `sharding`, do not change the
//! values of the result and are ignored.

use ndarray::{CowArray, IxDyn};
use num_traits::AsPrimitive;
use pyo3::{PyResult, prelude::*, types::PyDict};

use crate::dtype::{DType, DynValue};
use crate::parse::parse_parameter;

/// The `convert_element_type` primitive with its target dtype.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvertElementType {
    /// The dtype of the result.
    pub new_dtype: DType,
}

/// A numeric element type that can be cast to each numeric dtype with the Rust `as` operator.
///
/// The `as` casts have the same results as the XLA conversions. An integer cast to a narrower
/// integer type wraps around. A float cast to an integer type rounds toward zero, saturates at the
/// bounds of the type and maps NaN to 0.
trait NumericCast:
    Copy
    + PartialEq
    + num_traits::Zero
    + AsPrimitive<i8>
    + AsPrimitive<i16>
    + AsPrimitive<i32>
    + AsPrimitive<i64>
    + AsPrimitive<u8>
    + AsPrimitive<u16>
    + AsPrimitive<u32>
    + AsPrimitive<u64>
    + AsPrimitive<f32>
    + AsPrimitive<f64>
{
}

impl<T> NumericCast for T where
    T: Copy
        + PartialEq
        + num_traits::Zero
        + AsPrimitive<i8>
        + AsPrimitive<i16>
        + AsPrimitive<i32>
        + AsPrimitive<i64>
        + AsPrimitive<u8>
        + AsPrimitive<u16>
        + AsPrimitive<u32>
        + AsPrimitive<u64>
        + AsPrimitive<f32>
        + AsPrimitive<f64>
{
}

/// Cast each element of a numeric array to the target dtype. A cast to boolean compares each
/// element with zero.
fn convert_numeric<'r, T: NumericCast>(array: &CowArray<T, IxDyn>, target: DType) -> DynValue<'r> {
    match target {
        DType::Bool => DynValue::Bool(array.mapv(|element| element != T::zero()).into()),
        DType::I8 => DynValue::I8(array.mapv(AsPrimitive::as_).into()),
        DType::I16 => DynValue::I16(array.mapv(AsPrimitive::as_).into()),
        DType::I32 => DynValue::I32(array.mapv(AsPrimitive::as_).into()),
        DType::I64 => DynValue::I64(array.mapv(AsPrimitive::as_).into()),
        DType::U8 => DynValue::U8(array.mapv(AsPrimitive::as_).into()),
        DType::U16 => DynValue::U16(array.mapv(AsPrimitive::as_).into()),
        DType::U32 => DynValue::U32(array.mapv(AsPrimitive::as_).into()),
        DType::U64 => DynValue::U64(array.mapv(AsPrimitive::as_).into()),
        DType::F32 => DynValue::F32(array.mapv(AsPrimitive::as_).into()),
        DType::F64 => DynValue::F64(array.mapv(AsPrimitive::as_).into()),
    }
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
            DynValue::Bool(array) if target == DType::Bool => {
                DynValue::Bool(array.to_owned().into())
            }
            // Rust cannot cast a boolean to a float directly, so the value is cast to `u8` first. A
            // boolean becomes 0 or 1.
            DynValue::Bool(array) => convert_numeric(&array.mapv(u8::from).into(), target),
            DynValue::I8(array) => convert_numeric(array, target),
            DynValue::I16(array) => convert_numeric(array, target),
            DynValue::I32(array) => convert_numeric(array, target),
            DynValue::I64(array) => convert_numeric(array, target),
            DynValue::U8(array) => convert_numeric(array, target),
            DynValue::U16(array) => convert_numeric(array, target),
            DynValue::U32(array) => convert_numeric(array, target),
            DynValue::U64(array) => convert_numeric(array, target),
            DynValue::F32(array) => convert_numeric(array, target),
            DynValue::F64(array) => convert_numeric(array, target),
        }
    }
}

#[cfg(test)]
mod tests {
    //! Tests for the `convert_element_type` and `bitcast_convert_type` primitives.

    use super::*;
    use crate::dtype::assert_value_eq;
    use ndarray::array;

    /// The `convert_element_type` primitive keeps the values of a boolean array for a boolean
    /// target.
    #[test]
    fn convert_element_type_keeps_boolean_values() {
        let conversion = ConvertElementType {
            new_dtype: DType::Bool,
        };
        let value = DynValue::Bool(array![true, false].into_dyn().into());
        let result = conversion.evaluate(&value);
        assert_value_eq!(result, Bool, array![true, false].into_dyn());
    }

    /// The `convert_element_type` primitive casts a boolean array to `int64` as zero and one.
    #[test]
    fn convert_element_type_casts_boolean_to_int64() {
        let conversion = ConvertElementType {
            new_dtype: DType::I64,
        };
        let value = DynValue::Bool(array![true, false].into_dyn().into());
        let result = conversion.evaluate(&value);
        assert_value_eq!(result, I64, array![1i64, 0].into_dyn());
    }

    /// The `convert_element_type` primitive casts a boolean array to `float64` as zero and one.
    #[test]
    fn convert_element_type_casts_boolean_to_float64() {
        let conversion = ConvertElementType {
            new_dtype: DType::F64,
        };
        let value = DynValue::Bool(array![true, false].into_dyn().into());
        let result = conversion.evaluate(&value);
        assert_value_eq!(result, F64, array![1.0f64, 0.0].into_dyn());
    }

    /// The `convert_element_type` primitive casts an `int64` array to `float32`.
    #[test]
    fn convert_element_type_casts_int64_to_float32() {
        let conversion = ConvertElementType {
            new_dtype: DType::F32,
        };
        let value = DynValue::I64(array![3, -2].into_dyn().into());
        let result = conversion.evaluate(&value);
        assert_value_eq!(result, F32, array![3.0f32, -2.0].into_dyn());
    }

    /// The `convert_element_type` primitive casts a `float64` array to boolean, where zero is
    /// false.
    #[test]
    fn convert_element_type_casts_float64_to_boolean() {
        let conversion = ConvertElementType {
            new_dtype: DType::Bool,
        };
        let value = DynValue::F64(array![0.0, 2.5].into_dyn().into());
        let result = conversion.evaluate(&value);
        assert_value_eq!(result, Bool, array![false, true].into_dyn());
    }
}
