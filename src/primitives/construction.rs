//! The primitives that create an array from several operands or from a shape.

use ndarray::{ArrayD, Axis, CowArray, IxDyn, Slice as AxisSlice};
use num_complex::Complex;
use pyo3::{PyResult, prelude::*, types::PyDict};

use super::create_invalid_parameter_error;
use crate::dtype::{DType, DynValue, dispatch_all_same_dtype};
use crate::parse::parse_parameter;

/// The `concatenate` primitive, which joins arrays along one axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Concatenate {
    /// The axis along which the arrays are joined.
    pub dimension: usize,
}

impl Concatenate {
    /// Read the `dimension` parameter.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        Ok(Concatenate {
            dimension: parse_parameter(parameters, "dimension")?,
        })
    }

    /// Join the inputs along the axis. All inputs must have the same dtype.
    pub fn evaluate<'r>(self, inputs: &[DynValue]) -> PyResult<DynValue<'r>> {
        if let Some(first) = inputs.first()
            && self.dimension >= first.shape().len()
        {
            return Err(create_invalid_parameter_error(
                "concatenate",
                format!(
                    "The axis {} is not an axis of the operands.",
                    self.dimension
                ),
            ));
        }
        dispatch_all_same_dtype!(inputs, |arrays| {
            let views: Vec<_> = arrays.iter().map(|array| array.view()).collect();
            ndarray::concatenate(Axis(self.dimension), &views).map_err(|error| {
                create_invalid_parameter_error(
                    "concatenate",
                    format!("The operands do not have matching shapes: {error}."),
                )
            })
        })
    }
}

/// The `stack` primitive, which joins arrays of the same shape along a new axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stack {
    /// The position of the new axis in the result. A negative position counts from the end.
    pub axis: i64,
}

impl Stack {
    /// Read the `axis` parameter.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        Ok(Stack {
            axis: parse_parameter(parameters, "axis")?,
        })
    }

    /// Join the inputs along the new axis. All inputs must have the same shape and dtype.
    pub fn evaluate<'r>(self, inputs: &[DynValue]) -> PyResult<DynValue<'r>> {
        let Some(first) = inputs.first() else {
            return Err(create_invalid_parameter_error(
                "stack",
                "The primitive needs at least one operand.".to_string(),
            ));
        };
        // The result has one more axis than the operands, so its rank decides the valid range.
        let result_rank = first.shape().len() as i64 + 1;
        if self.axis < -result_rank || self.axis >= result_rank {
            return Err(create_invalid_parameter_error(
                "stack",
                format!("The axis {} is not an axis of the result.", self.axis),
            ));
        }
        let axis = self.axis.rem_euclid(result_rank) as usize;
        dispatch_all_same_dtype!(inputs, |arrays| {
            let views: Vec<_> = arrays.iter().map(|array| array.view()).collect();
            ndarray::stack(Axis(axis), &views).map_err(|error| {
                create_invalid_parameter_error(
                    "stack",
                    format!("The operands do not have the same shape: {error}."),
                )
            })
        })
    }
}

/// The `pad` primitive, which adds elements with a constant value around and between the elements
/// of an array.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pad {
    /// The number of elements to add before, after and between the elements, for each axis. A
    /// negative number before or after removes elements.
    pub padding_config: Box<[(i64, i64, i64)]>,
}

impl Pad {
    /// Read the `padding_config` parameter.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        let padding_config: Vec<(i64, i64, i64)> = parse_parameter(parameters, "padding_config")?;
        Ok(Pad {
            padding_config: padding_config.into_boxed_slice(),
        })
    }

    /// Pad the first input with the value in the second input, which is a scalar.
    pub fn evaluate<'r>(&self, inputs: &[DynValue]) -> PyResult<DynValue<'r>> {
        if inputs.len() != 2 {
            return Err(super::create_input_count_error(2, inputs.len()));
        }
        if !inputs[1].shape().is_empty() {
            return Err(create_invalid_parameter_error(
                "pad",
                format!(
                    "The padding value must be a scalar, but has the shape {:?}.",
                    inputs[1].shape()
                ),
            ));
        }
        dispatch_all_same_dtype!(inputs, |arrays| {
            pad(arrays[0], arrays[1][IxDyn(&[])], &self.padding_config)
        })
    }
}

/// Pad an array with `padding_value`.
///
/// For each axis, the function adds `low` elements before the first element and `high` elements
/// after the last element. It adds `interior` elements between each pair of neighbors. A negative
/// `low` or `high` removes elements. The function creates the result filled with the padding value,
/// and then copies the elements of the input that are not removed.
fn pad<T>(
    array: &CowArray<T, IxDyn>,
    padding_value: T,
    padding_config: &[(i64, i64, i64)],
) -> PyResult<ArrayD<T>>
where
    T: Clone,
{
    if padding_config.len() != array.ndim() {
        return Err(create_invalid_parameter_error(
            "pad",
            format!(
                "The padding configuration has {} entries for an operand with {} axes.",
                padding_config.len(),
                array.ndim()
            ),
        ));
    }
    let mut result_shape = Vec::with_capacity(array.ndim());
    for (&size, &(low, high, interior)) in array.shape().iter().zip(padding_config) {
        let size = size as i64;
        let between = (size - 1).max(0) * interior;
        let result_size = low + high + size + between;
        if interior < 0 || result_size < 0 {
            return Err(create_invalid_parameter_error(
                "pad",
                format!(
                    "The padding ({low}, {high}, {interior}) is invalid for an axis of size {size}."
                ),
            ));
        }
        result_shape.push(result_size as usize);
    }
    let mut result = ArrayD::from_elem(IxDyn(&result_shape), padding_value);

    // Find the range of input elements that is inside the result on each axis. An element with the
    // index `i` is copied to the index `low + i * (interior + 1)`.
    let mut input_part = array.view();
    let mut result_part = result.view_mut();
    for (axis, &(low, _, interior)) in padding_config.iter().enumerate() {
        let step = interior + 1;
        let size = array.shape()[axis] as i64;
        let result_size = result_shape[axis] as i64;
        let first = if low < 0 { (-low + step - 1) / step } else { 0 };
        let end = if result_size > low {
            ((result_size - low + step - 1) / step).min(size)
        } else {
            0
        };
        if first >= end {
            // No element of the input is inside the result, so the result has only padding.
            return Ok(result);
        }
        let result_first = low + first * step;
        let result_end = result_first + (end - first - 1) * step + 1;
        input_part.slice_axis_inplace(
            Axis(axis),
            AxisSlice::new(first as isize, Some(end as isize), 1),
        );
        result_part.slice_axis_inplace(
            Axis(axis),
            AxisSlice::new(
                result_first as isize,
                Some(result_end as isize),
                step as isize,
            ),
        );
    }
    result_part.assign(&input_part);
    Ok(result)
}

/// The `iota` primitive, which creates an array whose elements count up along one axis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Iota {
    /// The dtype of the result.
    pub dtype: DType,
    /// The shape of the result.
    pub shape: Box<[usize]>,
    /// The axis along which the elements count up.
    pub dimension: usize,
}

impl Iota {
    /// Read the `dtype`, `shape` and `dimension` parameters. The `sharding` parameter does not
    /// change the values of the result and is ignored.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        let shape: Vec<usize> = parse_parameter(parameters, "shape")?;
        Ok(Iota {
            dtype: parse_parameter(parameters, "dtype")?,
            shape: shape.into_boxed_slice(),
            dimension: parse_parameter(parameters, "dimension")?,
        })
    }

    /// Create the array. The primitive has no operands.
    pub fn evaluate<'r>(&self) -> PyResult<DynValue<'r>> {
        let shape = &self.shape;
        let dimension = self.dimension;
        Ok(match self.dtype {
            DType::I8 => {
                DynValue::I8(create_index_array(shape, dimension, |index| index as i8)?.into())
            }
            DType::I16 => {
                DynValue::I16(create_index_array(shape, dimension, |index| index as i16)?.into())
            }
            DType::I32 => {
                DynValue::I32(create_index_array(shape, dimension, |index| index as i32)?.into())
            }
            DType::I64 => {
                DynValue::I64(create_index_array(shape, dimension, |index| index as i64)?.into())
            }
            DType::U8 => {
                DynValue::U8(create_index_array(shape, dimension, |index| index as u8)?.into())
            }
            DType::U16 => {
                DynValue::U16(create_index_array(shape, dimension, |index| index as u16)?.into())
            }
            DType::U32 => {
                DynValue::U32(create_index_array(shape, dimension, |index| index as u32)?.into())
            }
            DType::U64 => {
                DynValue::U64(create_index_array(shape, dimension, |index| index as u64)?.into())
            }
            DType::F32 => {
                DynValue::F32(create_index_array(shape, dimension, |index| index as f32)?.into())
            }
            DType::F64 => {
                DynValue::F64(create_index_array(shape, dimension, |index| index as f64)?.into())
            }
            DType::F16 => DynValue::F16(
                create_index_array(shape, dimension, |index| half::f16::from_f64(index as f64))?
                    .into(),
            ),
            DType::BF16 => DynValue::BF16(
                create_index_array(shape, dimension, |index| half::bf16::from_f64(index as f64))?
                    .into(),
            ),
            DType::C64 => DynValue::C64(
                create_index_array(shape, dimension, |index| Complex::from(index as f32))?.into(),
            ),
            DType::C128 => DynValue::C128(
                create_index_array(shape, dimension, |index| Complex::from(index as f64))?.into(),
            ),
            DType::Bool => {
                return Err(create_invalid_parameter_error(
                    "iota",
                    "The dtype `bool` is not supported.".to_string(),
                ));
            }
        })
    }
}

/// Create an array in which each element is its index along `dimension`, converted by
/// `convert_index`.
///
/// An index that does not fit an integer dtype wraps around, as in XLA.
fn create_index_array<T>(
    shape: &[usize],
    dimension: usize,
    convert_index: impl Fn(usize) -> T,
) -> PyResult<ArrayD<T>> {
    if dimension >= shape.len() {
        return Err(create_invalid_parameter_error(
            "iota",
            format!("The axis {dimension} is not an axis of the shape {shape:?}."),
        ));
    }
    Ok(ArrayD::from_shape_fn(IxDyn(shape), |index| {
        convert_index(index[dimension])
    }))
}

#[cfg(test)]
mod tests {
    //! Tests for the primitives that create an array.

    use super::{Concatenate, Iota, Pad, Stack};
    use crate::dtype::assert_value_eq;
    use crate::dtype::{DType, DynValue};
    use ndarray::array;
    use pyo3::PyResult;
    use pyo3::exceptions::{PyTypeError, PyValueError};
    use pyo3::prelude::Python;

    /// Assert that the result is an error of the type `E`.
    fn assert_error<E: pyo3::type_object::PyTypeInfo>(result: PyResult<impl std::fmt::Debug>) {
        Python::initialize();
        Python::attach(|py| {
            assert!(result.unwrap_err().is_instance_of::<E>(py));
        });
    }

    /// Create a `float32` vector value.
    fn vector(values: &[f32]) -> DynValue<'static> {
        DynValue::F32(ndarray::Array1::from(values.to_vec()).into_dyn().into())
    }

    /// Create a `float32` scalar value.
    fn scalar(value: f32) -> DynValue<'static> {
        DynValue::F32(ndarray::arr0(value).into_dyn().into())
    }

    /// The `concatenate` primitive joins vectors.
    #[test]
    fn concatenate_joins_vectors() {
        let result = Concatenate { dimension: 0 }
            .evaluate(&[vector(&[1.0]), vector(&[2.0, 3.0])])
            .unwrap();
        assert_value_eq!(result, F32, array![1.0f32, 2.0, 3.0].into_dyn());
    }

    /// The `concatenate` primitive raises a `ValueError` for no operands, for an axis that does
    /// not exist and for operands with different shapes.
    #[test]
    fn concatenate_rejects_invalid_input() {
        assert_error::<PyValueError>(Concatenate { dimension: 0 }.evaluate(&[]));
        assert_error::<PyValueError>(Concatenate { dimension: 1 }.evaluate(&[vector(&[1.0])]));
        let matrix = DynValue::F32(array![[1.0f32]].into_dyn().into());
        assert_error::<PyValueError>(
            Concatenate { dimension: 0 }.evaluate(&[vector(&[1.0]), matrix]),
        );
    }

    /// The `concatenate` primitive raises a `TypeError` for operands with different dtypes.
    #[test]
    fn concatenate_rejects_mixed_dtypes() {
        let integers = DynValue::I32(array![1].into_dyn().into());
        assert_error::<PyTypeError>(
            Concatenate { dimension: 0 }.evaluate(&[vector(&[1.0]), integers]),
        );
    }

    /// The `stack` primitive creates a new axis at a positive or a negative position.
    #[test]
    fn stack_creates_a_new_axis() {
        let operands = [vector(&[1.0, 2.0]), vector(&[3.0, 4.0])];
        let first = Stack { axis: 0 }.evaluate(&operands).unwrap();
        assert_value_eq!(first, F32, array![[1.0f32, 2.0], [3.0, 4.0]].into_dyn());
        let last = Stack { axis: -1 }.evaluate(&operands).unwrap();
        assert_value_eq!(last, F32, array![[1.0f32, 3.0], [2.0, 4.0]].into_dyn());
        let scalars = Stack { axis: 0 }
            .evaluate(&[scalar(1.0), scalar(2.0)])
            .unwrap();
        assert_value_eq!(scalars, F32, array![1.0f32, 2.0].into_dyn());
    }

    /// The `stack` primitive raises a `ValueError` for no operands, for an axis outside the
    /// result and for operands with different shapes.
    #[test]
    fn stack_rejects_invalid_input() {
        assert_error::<PyValueError>(Stack { axis: 0 }.evaluate(&[]));
        assert_error::<PyValueError>(Stack { axis: 2 }.evaluate(&[vector(&[1.0])]));
        assert_error::<PyValueError>(Stack { axis: -3 }.evaluate(&[vector(&[1.0])]));
        assert_error::<PyValueError>(
            Stack { axis: 0 }.evaluate(&[vector(&[1.0]), vector(&[1.0, 2.0])]),
        );
    }

    /// The `stack` primitive raises a `TypeError` for operands with different dtypes.
    #[test]
    fn stack_rejects_mixed_dtypes() {
        let integers = DynValue::I32(array![1].into_dyn().into());
        assert_error::<PyTypeError>(Stack { axis: 0 }.evaluate(&[vector(&[1.0]), integers]));
    }

    /// The `pad` primitive adds, removes and interleaves elements.
    #[test]
    fn pad_adds_removes_and_interleaves() {
        let pad = Pad {
            padding_config: Box::new([(1, -1, 1)]),
        };
        let result = pad
            .evaluate(&[vector(&[1.0, 2.0, 3.0]), scalar(9.0)])
            .unwrap();
        assert_value_eq!(result, F32, array![9.0f32, 1.0, 9.0, 2.0, 9.0].into_dyn());
    }

    /// The `pad` primitive raises a `ValueError` for invalid operands and parameters.
    ///
    /// Examples are a padding value that is not a scalar, a negative interior padding and a result
    /// of negative size.
    #[test]
    fn pad_rejects_invalid_input() {
        let pad = Pad {
            padding_config: Box::new([(0, 0, 0)]),
        };
        assert_error::<PyValueError>(pad.evaluate(&[vector(&[1.0])]));
        assert_error::<PyValueError>(pad.evaluate(&[vector(&[1.0]), vector(&[1.0])]));
        let wrong_length = Pad {
            padding_config: Box::new([(0, 0, 0), (0, 0, 0)]),
        };
        assert_error::<PyValueError>(wrong_length.evaluate(&[vector(&[1.0]), scalar(0.0)]));
        let negative_interior = Pad {
            padding_config: Box::new([(0, 0, -1)]),
        };
        assert_error::<PyValueError>(negative_interior.evaluate(&[vector(&[1.0]), scalar(0.0)]));
        let negative_size = Pad {
            padding_config: Box::new([(-5, 0, 0)]),
        };
        assert_error::<PyValueError>(negative_size.evaluate(&[vector(&[1.0]), scalar(0.0)]));
    }

    /// The `iota` primitive counts along the chosen axis for each dtype.
    #[test]
    fn iota_counts_along_axis() {
        let result = Iota {
            dtype: DType::F64,
            shape: Box::new([2, 3]),
            dimension: 1,
        }
        .evaluate()
        .unwrap();
        assert_value_eq!(
            result,
            F64,
            array![[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]].into_dyn()
        );
        for dtype in [
            DType::I8,
            DType::I16,
            DType::I32,
            DType::I64,
            DType::U8,
            DType::U16,
            DType::U32,
            DType::U64,
            DType::F32,
        ] {
            let iota = Iota {
                dtype,
                shape: Box::new([3]),
                dimension: 0,
            };
            assert_eq!(iota.evaluate().unwrap().dtype(), dtype);
        }
    }

    /// The `iota` primitive raises a `ValueError` for a boolean dtype and for an axis that does
    /// not exist.
    #[test]
    fn iota_rejects_invalid_parameters() {
        let boolean = Iota {
            dtype: DType::Bool,
            shape: Box::new([2]),
            dimension: 0,
        };
        assert_error::<PyValueError>(boolean.evaluate());
        let missing_axis = Iota {
            dtype: DType::I32,
            shape: Box::new([2]),
            dimension: 1,
        };
        assert_error::<PyValueError>(missing_axis.evaluate());
    }

    /// An index that does not fit the dtype wraps around.
    #[test]
    fn iota_wraps_large_indices() {
        let iota = Iota {
            dtype: DType::I8,
            shape: Box::new([130]),
            dimension: 0,
        };
        let expected = ndarray::Array1::from_shape_fn(130, |index| index as i8).into_dyn();
        assert_value_eq!(iota.evaluate().unwrap(), I8, expected);
    }
}
