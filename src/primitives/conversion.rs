//! The `convert_element_type` and `bitcast_convert_type` primitives, which both change the dtype of
//! an array.
//!
//! These primitives are separate from the other primitives with one operand, because their
//! parameter selects the output dtype. The other parameters of `convert_element_type`, `weak_type`
//! and `sharding`, do not change the values of the result and are ignored.
//!
//! `bitcast_convert_type` keeps the bits of each element and reads them as the new dtype. The bytes
//! are read in the native byte order, which is the order that NumPy uses for `view`.

use ndarray::{ArrayD, CowArray, IxDyn};
use num_complex::Complex;
use num_traits::AsPrimitive;
use pyo3::{
    PyResult,
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::PyDict,
};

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
    + AsPrimitive<half::f16>
    + AsPrimitive<half::bf16>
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
        + AsPrimitive<half::f16>
        + AsPrimitive<half::bf16>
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
        DType::F16 => DynValue::F16(array.mapv(AsPrimitive::as_).into()),
        DType::BF16 => DynValue::BF16(array.mapv(AsPrimitive::as_).into()),
        DType::F32 => DynValue::F32(array.mapv(AsPrimitive::as_).into()),
        DType::F64 => DynValue::F64(array.mapv(AsPrimitive::as_).into()),
        DType::C64 => DynValue::C64(
            array
                .mapv(|element| Complex::new(AsPrimitive::<f32>::as_(element), 0.0))
                .into(),
        ),
        DType::C128 => DynValue::C128(
            array
                .mapv(|element| Complex::new(AsPrimitive::<f64>::as_(element), 0.0))
                .into(),
        ),
    }
}

/// Cast each element of a complex array to the target dtype. A cast to a complex dtype casts the
/// real and imaginary parts. A cast to boolean compares each element with zero. A cast to another
/// dtype discards the imaginary part.
fn convert_complex<'r, T: NumericCast>(
    array: &CowArray<Complex<T>, IxDyn>,
    target: DType,
) -> DynValue<'r> {
    match target {
        // Like JAX, a conversion to a real dtype drops the imaginary part first.
        DType::Bool => DynValue::Bool(array.mapv(|element| element.re != T::zero()).into()),
        DType::C64 => DynValue::C64(
            array
                .mapv(|element| {
                    Complex::new(
                        AsPrimitive::<f32>::as_(element.re),
                        AsPrimitive::<f32>::as_(element.im),
                    )
                })
                .into(),
        ),
        DType::C128 => DynValue::C128(
            array
                .mapv(|element| {
                    Complex::new(
                        AsPrimitive::<f64>::as_(element.re),
                        AsPrimitive::<f64>::as_(element.im),
                    )
                })
                .into(),
        ),
        _ => convert_numeric(&array.mapv(|element| element.re).into(), target),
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
            DynValue::F16(array) => convert_numeric(array, target),
            DynValue::BF16(array) => convert_numeric(array, target),
            DynValue::F32(array) => convert_numeric(array, target),
            DynValue::F64(array) => convert_numeric(array, target),
            DynValue::C64(array) => convert_complex(array, target),
            DynValue::C128(array) => convert_complex(array, target),
        }
    }
}

/// The `bitcast_convert_type` primitive with its target dtype.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BitcastConvertType {
    /// The dtype of the result, which reads the bits of the operand.
    pub new_dtype: DType,
}

/// A numeric element type whose bytes are read and written in the native byte order.
trait NativeBytes: Copy {
    /// The number of bytes in one element.
    const SIZE: usize;

    /// Append the bytes of the element to `bytes`.
    fn append_native_bytes(self, bytes: &mut Vec<u8>);

    /// Create an element from `chunk`, which contains `SIZE` bytes.
    fn from_native_bytes(chunk: &[u8]) -> Self;
}

/// Implement `NativeBytes` for each numeric element type.
macro_rules! impl_native_bytes {
    ($($element:ty),+ $(,)?) => {
        $(
            impl NativeBytes for $element {
                const SIZE: usize = std::mem::size_of::<$element>();

                fn append_native_bytes(self, bytes: &mut Vec<u8>) {
                    bytes.extend_from_slice(&self.to_ne_bytes());
                }

                fn from_native_bytes(chunk: &[u8]) -> Self {
                    let mut buffer = [0u8; std::mem::size_of::<$element>()];
                    buffer.copy_from_slice(chunk);
                    <$element>::from_ne_bytes(buffer)
                }
            }
        )+
    };
}

impl_native_bytes!(i8, i16, i32, i64, u8, u16, u32, u64, f32, f64);

/// Implement `NativeBytes` for a half-precision type, which stores its bits in a `u16`.
macro_rules! impl_half_native_bytes {
    ($($element:ty),+ $(,)?) => {
        $(
            impl NativeBytes for $element {
                const SIZE: usize = 2;

                fn append_native_bytes(self, bytes: &mut Vec<u8>) {
                    bytes.extend_from_slice(&self.to_bits().to_ne_bytes());
                }

                fn from_native_bytes(chunk: &[u8]) -> Self {
                    let mut buffer = [0u8; 2];
                    buffer.copy_from_slice(chunk);
                    <$element>::from_bits(u16::from_ne_bytes(buffer))
                }
            }
        )+
    };
}

impl_half_native_bytes!(half::f16, half::bf16);

/// Reinterpret the bytes of each element of `array` as elements of the dtype `target`.
fn bitcast_array<'r, S: NativeBytes>(
    array: &CowArray<S, IxDyn>,
    target: DType,
) -> PyResult<DynValue<'r>> {
    let mut bytes = Vec::with_capacity(array.len() * S::SIZE);
    for &element in array.iter() {
        element.append_native_bytes(&mut bytes);
    }
    let source_shape = array.shape();
    match target {
        DType::Bool => Err(PyTypeError::new_err(
            "The primitive `bitcast_convert_type` does not support the destination dtype `bool` \
             unless the operand dtype is `bool`.",
        )),
        DType::I8 => Ok(DynValue::I8(
            reinterpret_bytes::<i8>(&bytes, source_shape, S::SIZE)?.into(),
        )),
        DType::I16 => Ok(DynValue::I16(
            reinterpret_bytes::<i16>(&bytes, source_shape, S::SIZE)?.into(),
        )),
        DType::I32 => Ok(DynValue::I32(
            reinterpret_bytes::<i32>(&bytes, source_shape, S::SIZE)?.into(),
        )),
        DType::I64 => Ok(DynValue::I64(
            reinterpret_bytes::<i64>(&bytes, source_shape, S::SIZE)?.into(),
        )),
        DType::U8 => Ok(DynValue::U8(
            reinterpret_bytes::<u8>(&bytes, source_shape, S::SIZE)?.into(),
        )),
        DType::U16 => Ok(DynValue::U16(
            reinterpret_bytes::<u16>(&bytes, source_shape, S::SIZE)?.into(),
        )),
        DType::U32 => Ok(DynValue::U32(
            reinterpret_bytes::<u32>(&bytes, source_shape, S::SIZE)?.into(),
        )),
        DType::U64 => Ok(DynValue::U64(
            reinterpret_bytes::<u64>(&bytes, source_shape, S::SIZE)?.into(),
        )),
        DType::F16 => Ok(DynValue::F16(
            reinterpret_bytes::<half::f16>(&bytes, source_shape, S::SIZE)?.into(),
        )),
        DType::BF16 => Ok(DynValue::BF16(
            reinterpret_bytes::<half::bf16>(&bytes, source_shape, S::SIZE)?.into(),
        )),
        DType::F32 => Ok(DynValue::F32(
            reinterpret_bytes::<f32>(&bytes, source_shape, S::SIZE)?.into(),
        )),
        DType::F64 => Ok(DynValue::F64(
            reinterpret_bytes::<f64>(&bytes, source_shape, S::SIZE)?.into(),
        )),
        DType::C64 | DType::C128 => Err(PyTypeError::new_err(
            "The primitive `bitcast_convert_type` does not support complex dtypes.",
        )),
    }
}

/// Create an array of the element type `T` from `bytes`. These are the native bytes of an array
/// with the shape `source_shape` and elements of `source_size` bytes.
fn reinterpret_bytes<T: NativeBytes>(
    bytes: &[u8],
    source_shape: &[usize],
    source_size: usize,
) -> PyResult<ArrayD<T>> {
    let shape = derive_bitcast_shape::<T>(source_shape, source_size)?;
    let elements: Vec<T> = bytes
        .chunks_exact(T::SIZE)
        .map(T::from_native_bytes)
        .collect();
    Ok(ArrayD::from_shape_vec(shape, elements)
        .expect("The number of bytes matches the shape of the result."))
}

/// Derive the shape of the `bitcast_convert_type` result for the element type `T`.
///
/// Equal item sizes keep the shape. A smaller item size appends an axis, whose length is the number
/// of `T` elements in each source element. A larger item size requires the last axis to have that
/// number of elements, and removes the axis.
fn derive_bitcast_shape<T: NativeBytes>(
    source_shape: &[usize],
    source_size: usize,
) -> PyResult<Vec<usize>> {
    if T::SIZE == source_size {
        Ok(source_shape.to_vec())
    } else if T::SIZE < source_size {
        let mut shape = source_shape.to_vec();
        shape.push(source_size / T::SIZE);
        Ok(shape)
    } else {
        let ratio = T::SIZE / source_size;
        match source_shape.split_last() {
            Some((&last_axis_length, leading_axis_lengths)) if last_axis_length == ratio => {
                Ok(leading_axis_lengths.to_vec())
            }
            _ => Err(PyValueError::new_err(format!(
                "The primitive `bitcast_convert_type` needs a last axis of length {ratio}, \
                 because the new dtype has a larger item size, but the shape is {source_shape:?}."
            ))),
        }
    }
}

impl BitcastConvertType {
    /// Read the target dtype from the `new_dtype` parameter.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        Ok(BitcastConvertType {
            new_dtype: parse_parameter(parameters, "new_dtype")?,
        })
    }

    /// Reinterpret the bits of each element of `value` as the target dtype.
    pub fn evaluate<'r>(self, value: &DynValue) -> PyResult<DynValue<'r>> {
        let target = self.new_dtype;
        match value {
            DynValue::Bool(array) if target == DType::Bool => {
                Ok(DynValue::Bool(array.to_owned().into()))
            }
            DynValue::Bool(_) => Err(PyTypeError::new_err(
                "The primitive `bitcast_convert_type` does not support the operand dtype `bool` \
                 unless the destination dtype is `bool`.",
            )),
            DynValue::I8(array) => bitcast_array(array, target),
            DynValue::I16(array) => bitcast_array(array, target),
            DynValue::I32(array) => bitcast_array(array, target),
            DynValue::I64(array) => bitcast_array(array, target),
            DynValue::U8(array) => bitcast_array(array, target),
            DynValue::U16(array) => bitcast_array(array, target),
            DynValue::U32(array) => bitcast_array(array, target),
            DynValue::U64(array) => bitcast_array(array, target),
            DynValue::F16(array) => bitcast_array(array, target),
            DynValue::BF16(array) => bitcast_array(array, target),
            DynValue::F32(array) => bitcast_array(array, target),
            DynValue::F64(array) => bitcast_array(array, target),
            DynValue::C64(_) | DynValue::C128(_) => Err(PyTypeError::new_err(
                "The primitive `bitcast_convert_type` does not support complex dtypes.",
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    //! Tests for the `convert_element_type` and `bitcast_convert_type` primitives.

    use super::{
        BitcastConvertType, Complex, ConvertElementType, DType, DynValue, derive_bitcast_shape,
    };
    use crate::dtype::assert_value_eq;
    use ndarray::array;
    use pyo3::Python;
    use pyo3::exceptions::{PyTypeError, PyValueError};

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

    /// The `bitcast_convert_type` primitive reads the bits of `float32` elements as `uint32`.
    #[test]
    fn bitcast_reads_float32_bits_as_uint32() {
        let bitcast = BitcastConvertType {
            new_dtype: DType::U32,
        };
        let value = DynValue::F32(array![1.0f32, -0.0].into_dyn().into());
        let result = bitcast.evaluate(&value).unwrap();
        assert_value_eq!(result, U32, array![0x3f80_0000u32, 0x8000_0000].into_dyn());
    }

    /// The `bitcast_convert_type` primitive splits each `uint32` element into four `uint8` elements
    /// in the native byte order, and appends the axis for them.
    #[test]
    fn bitcast_splits_uint32_into_uint8_in_native_order() {
        let bitcast = BitcastConvertType {
            new_dtype: DType::U8,
        };
        let value = DynValue::U32(array![0x0102_0304u32].into_dyn().into());
        let result = bitcast.evaluate(&value).unwrap();
        let bytes = 0x0102_0304u32.to_ne_bytes();
        assert_value_eq!(
            result,
            U8,
            array![[bytes[0], bytes[1], bytes[2], bytes[3]]].into_dyn()
        );
    }

    /// The `bitcast_convert_type` primitive merges the last axis of `uint8` elements into `uint32`
    /// elements, and removes that axis.
    #[test]
    fn bitcast_merges_uint8_into_uint32_and_removes_last_axis() {
        let bitcast = BitcastConvertType {
            new_dtype: DType::U32,
        };
        let value = DynValue::U8(array![[1u8, 0, 0, 0], [0, 0, 0, 128]].into_dyn().into());
        let result = bitcast.evaluate(&value).unwrap();
        assert_value_eq!(result, U32, array![1u32, 0x8000_0000].into_dyn());
    }

    /// The `bitcast_convert_type` primitive keeps the shape for dtypes with equal item sizes.
    #[test]
    fn bitcast_keeps_shape_for_equal_item_size() {
        let bitcast = BitcastConvertType {
            new_dtype: DType::U8,
        };
        let value = DynValue::I8(array![-1i8, 127].into_dyn().into());
        let result = bitcast.evaluate(&value).unwrap();
        assert_value_eq!(result, U8, array![255u8, 127].into_dyn());
    }

    /// The `bitcast_convert_type` primitive returns a boolean operand as is for a boolean target.
    #[test]
    fn bitcast_keeps_boolean_operand_for_boolean_target() {
        let bitcast = BitcastConvertType {
            new_dtype: DType::Bool,
        };
        let value = DynValue::Bool(array![true, false].into_dyn().into());
        let result = bitcast.evaluate(&value).unwrap();
        assert_value_eq!(result, Bool, array![true, false].into_dyn());
    }

    /// The `bitcast_convert_type` primitive raises `TypeError` for a boolean operand and a numeric
    /// target.
    #[test]
    fn bitcast_rejects_boolean_operand_with_numeric_target() {
        Python::initialize();
        Python::attach(|py| {
            let bitcast = BitcastConvertType {
                new_dtype: DType::I32,
            };
            let value = DynValue::Bool(array![true].into_dyn().into());
            let error = bitcast.evaluate(&value).unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }

    /// The `bitcast_convert_type` primitive raises `TypeError` for a numeric operand and a boolean
    /// target.
    #[test]
    fn bitcast_rejects_numeric_operand_with_boolean_target() {
        Python::initialize();
        Python::attach(|py| {
            let bitcast = BitcastConvertType {
                new_dtype: DType::Bool,
            };
            let value = DynValue::U8(array![1u8].into_dyn().into());
            let error = bitcast.evaluate(&value).unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }

    /// The `bitcast_convert_type` primitive raises `ValueError` when the last axis does not have
    /// the number of elements that the larger item size needs.
    #[test]
    fn bitcast_rejects_last_axis_of_wrong_length() {
        Python::initialize();
        Python::attach(|py| {
            let bitcast = BitcastConvertType {
                new_dtype: DType::U32,
            };
            let value = DynValue::U8(array![1u8, 2, 3].into_dyn().into());
            let error = bitcast.evaluate(&value).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }

    /// The `derive_bitcast_shape` function raises `ValueError` for a scalar with a larger item
    /// size, because a scalar has no last axis.
    #[test]
    fn derive_bitcast_shape_rejects_scalar_for_larger_item_size() {
        Python::initialize();
        Python::attach(|py| {
            let error = derive_bitcast_shape::<u32>(&[], 1).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }

    /// The `bitcast_convert_type` primitive raises a `TypeError` for a complex operand and for a
    /// complex target.
    #[test]
    fn bitcast_rejects_complex_dtypes() {
        Python::initialize();
        Python::attach(|py| {
            let complex_value = DynValue::C64(array![Complex::new(1.0f32, 2.0)].into_dyn().into());
            let error = BitcastConvertType {
                new_dtype: DType::F32,
            }
            .evaluate(&complex_value)
            .unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
            let integer_value = DynValue::U32(array![1u32].into_dyn().into());
            let error = BitcastConvertType {
                new_dtype: DType::C64,
            }
            .evaluate(&integer_value)
            .unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }
}
