//! The primitives that read or write a rectangular part of an array.
//!
//! The static primitives (`slice` and `split`) have their bounds in their parameters. The dynamic
//! primitives read their start indices from scalar operands and clamp them, so that the part is
//! always inside the operand. This is the behavior of XLA.

use ndarray::{ArrayD, CowArray, IxDyn, Slice as AxisSlice};
use pyo3::{PyResult, exceptions::PyTypeError, prelude::*, types::PyDict};

use super::{copy_to_standard_layout, create_invalid_parameter_error};
use crate::dtype::{DynValue, dispatch_all, dispatch_all_same_dtype};
use crate::parse::parse_parameter;

/// The `slice` primitive, which reads a rectangular part of an array, with an optional stride.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaticSlice {
    /// The first index along each axis.
    pub start_indices: Box<[usize]>,
    /// The index after the last element along each axis.
    pub limit_indices: Box<[usize]>,
    /// The distance between elements along each axis. Without strides, the distance is 1.
    pub strides: Option<Box<[usize]>>,
}

impl StaticSlice {
    /// Read the `start_indices`, `limit_indices` and `strides` parameters.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        let start_indices: Vec<usize> = parse_parameter(parameters, "start_indices")?;
        let limit_indices: Vec<usize> = parse_parameter(parameters, "limit_indices")?;
        let strides: Option<Vec<usize>> = parse_parameter(parameters, "strides")?;
        Ok(StaticSlice {
            start_indices: start_indices.into_boxed_slice(),
            limit_indices: limit_indices.into_boxed_slice(),
            strides: strides.map(Vec::into_boxed_slice),
        })
    }

    /// Read the part of `value` that the parameters select.
    pub fn evaluate<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        dispatch_all!(value, |array| self.slice(array))
    }

    /// Read the part of an array that the parameters select.
    fn slice<T>(&self, array: &CowArray<T, IxDyn>) -> PyResult<ArrayD<T>>
    where
        T: Clone,
    {
        let ndim = array.ndim();
        if self.start_indices.len() != ndim
            || self.limit_indices.len() != ndim
            || self
                .strides
                .as_ref()
                .is_some_and(|strides| strides.len() != ndim)
        {
            return Err(create_invalid_parameter_error(
                "slice",
                format!("The bounds must have one entry for each of the {ndim} axes."),
            ));
        }
        let mut sliced = array.view();
        for axis in 0..ndim {
            let start = self.start_indices[axis];
            let limit = self.limit_indices[axis];
            let stride = self.strides.as_ref().map_or(1, |strides| strides[axis]);
            if start > limit || limit > array.shape()[axis] || stride == 0 {
                return Err(create_invalid_parameter_error(
                    "slice",
                    format!(
                        "The bounds {start}..{limit} with the stride {stride} do not fit axis \
                         {axis}, which has the size {}.",
                        array.shape()[axis]
                    ),
                ));
            }
            sliced.slice_axis_inplace(
                ndarray::Axis(axis),
                AxisSlice::new(start as isize, Some(limit as isize), stride as isize),
            );
        }
        Ok(copy_to_standard_layout(sliced))
    }
}

/// The `split` primitive, which cuts an array into parts along one axis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Split {
    /// The size of each part along the axis.
    pub sizes: Box<[usize]>,
    /// The axis to cut.
    pub axis: usize,
}

impl Split {
    /// Read the `sizes` and `axis` parameters.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        let sizes: Vec<usize> = parse_parameter(parameters, "sizes")?;
        let axis: usize = parse_parameter(parameters, "axis")?;
        Ok(Split {
            sizes: sizes.into_boxed_slice(),
            axis,
        })
    }

    /// Return the number of parts, which is the number of outputs.
    pub fn output_count(&self) -> usize {
        self.sizes.len()
    }

    /// Cut `value` into the parts.
    pub fn evaluate<'r>(&self, value: &DynValue) -> PyResult<Vec<DynValue<'r>>> {
        let axis_size = value.shape().get(self.axis).copied().ok_or_else(|| {
            create_invalid_parameter_error(
                "split",
                format!("The axis {} is not an axis of the operand.", self.axis),
            )
        })?;
        if self.sizes.iter().sum::<usize>() != axis_size {
            return Err(create_invalid_parameter_error(
                "split",
                format!(
                    "The sizes {:?} do not add up to the size {axis_size} of axis {}.",
                    self.sizes, self.axis
                ),
            ));
        }
        let mut parts = Vec::with_capacity(self.sizes.len());
        let mut start = 0;
        for &size in &self.sizes {
            let part: PyResult<DynValue<'r>> = dispatch_all!(value, |array| {
                Ok::<_, PyErr>(copy_to_standard_layout(array.slice_axis(
                    ndarray::Axis(self.axis),
                    AxisSlice::new(start as isize, Some((start + size) as isize), 1),
                )))
            });
            parts.push(part?);
            start += size;
        }
        Ok(parts)
    }
}

/// The `dynamic_slice` primitive, which reads a rectangular part of an array. The start indices
/// are scalar operands.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DynamicSlice {
    /// The size of the part along each axis.
    pub slice_sizes: Box<[usize]>,
}

impl DynamicSlice {
    /// Read the `slice_sizes` parameter.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        let slice_sizes: Vec<usize> = parse_parameter(parameters, "slice_sizes")?;
        Ok(DynamicSlice {
            slice_sizes: slice_sizes.into_boxed_slice(),
        })
    }

    /// Read the part of the first input that starts at the indices in the other inputs.
    pub fn evaluate<'r>(&self, inputs: &[DynValue]) -> PyResult<DynValue<'r>> {
        let (operand, index_values) = inputs
            .split_first()
            .ok_or_else(|| super::create_input_count_error(1 + self.slice_sizes.len(), 0))?;
        let starts = read_clamped_starts(
            "dynamic_slice",
            operand.shape(),
            &self.slice_sizes,
            index_values,
        )?;
        dispatch_all!(operand, |array| {
            let mut sliced = array.view();
            for (axis, (&start, &size)) in starts.iter().zip(&self.slice_sizes).enumerate() {
                sliced.slice_axis_inplace(
                    ndarray::Axis(axis),
                    AxisSlice::new(start as isize, Some((start + size) as isize), 1),
                );
            }
            Ok::<_, PyErr>(copy_to_standard_layout(sliced))
        })
    }
}

/// The `dynamic_update_slice` primitive, which replaces a rectangular part of an array. The
/// start indices are scalar operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DynamicUpdateSlice;

impl DynamicUpdateSlice {
    /// Copy the first input and replace the part that starts at the indices in the other inputs
    /// with the second input.
    pub fn evaluate<'r>(self, inputs: &[DynValue]) -> PyResult<DynValue<'r>> {
        let [operand, update, index_values @ ..] = inputs else {
            return Err(super::create_input_count_error(2, inputs.len()));
        };
        let starts = read_clamped_starts(
            "dynamic_update_slice",
            operand.shape(),
            update.shape(),
            index_values,
        )?;
        dispatch_all_same_dtype!(&[operand.view(), update.view()], |arrays| {
            let mut result = copy_to_standard_layout(arrays[0].view());
            let mut target: ndarray::ArrayViewMutD<'_, _> = result.view_mut();
            for (axis, (&start, &size)) in starts.iter().zip(update.shape()).enumerate() {
                target.slice_axis_inplace(
                    ndarray::Axis(axis),
                    AxisSlice::new(start as isize, Some((start + size) as isize), 1),
                );
            }
            target.assign(arrays[1]);
            Ok::<_, PyErr>(result)
        })
    }
}

/// Read the start indices from scalar operands and clamp each of them. A part with the size
/// `part_shape` then starts and ends inside the shape `operand_shape`.
fn read_clamped_starts(
    primitive: &str,
    operand_shape: &[usize],
    part_shape: &[usize],
    index_values: &[DynValue],
) -> PyResult<Vec<usize>> {
    if index_values.len() != operand_shape.len() || part_shape.len() != operand_shape.len() {
        return Err(create_invalid_parameter_error(
            primitive,
            format!(
                "The operand has {} axes, the part has {} axes and there are {} start indices.",
                operand_shape.len(),
                part_shape.len(),
                index_values.len()
            ),
        ));
    }
    let mut starts = Vec::with_capacity(operand_shape.len());
    for ((&operand_size, &part_size), index_value) in
        operand_shape.iter().zip(part_shape).zip(index_values)
    {
        if part_size > operand_size {
            return Err(create_invalid_parameter_error(
                primitive,
                format!("A part of size {part_size} does not fit an axis of size {operand_size}."),
            ));
        }
        let index = read_scalar_index(primitive, index_value)?;
        let largest_start = (operand_size - part_size) as i64;
        starts.push(index.clamp(0, largest_start) as usize);
    }
    Ok(starts)
}

/// Read an index from a scalar value of an integer dtype. An unsigned value above `i64::MAX`
/// becomes `i64::MAX`.
fn read_scalar_index(primitive: &str, value: &DynValue) -> PyResult<i64> {
    if !value.shape().is_empty() {
        return Err(create_invalid_parameter_error(
            primitive,
            format!(
                "The start indices must be scalars, but one has the shape {:?}.",
                value.shape()
            ),
        ));
    }
    let index = match value {
        DynValue::I8(array) => i64::from(array[IxDyn(&[])]),
        DynValue::I16(array) => i64::from(array[IxDyn(&[])]),
        DynValue::I32(array) => i64::from(array[IxDyn(&[])]),
        DynValue::I64(array) => array[IxDyn(&[])],
        DynValue::U8(array) => i64::from(array[IxDyn(&[])]),
        DynValue::U16(array) => i64::from(array[IxDyn(&[])]),
        DynValue::U32(array) => i64::from(array[IxDyn(&[])]),
        DynValue::U64(array) => i64::try_from(array[IxDyn(&[])]).unwrap_or(i64::MAX),
        DynValue::Bool(_)
        | DynValue::F16(_)
        | DynValue::BF16(_)
        | DynValue::F32(_)
        | DynValue::F64(_)
        | DynValue::C64(_)
        | DynValue::C128(_) => {
            return Err(PyTypeError::new_err(format!(
                "The primitive `{primitive}` expects start indices of an integer dtype, but \
                 received `{}`.",
                value.dtype().name()
            )));
        }
    };
    Ok(index)
}

#[cfg(test)]
mod tests {
    //! Tests for the slicing primitives.

    use super::{DynamicSlice, DynamicUpdateSlice, Split, StaticSlice};
    use crate::dtype::DynValue;
    use crate::dtype::assert_value_eq;
    use ndarray::array;
    use ndarray::{ArrayD, IxDyn};
    use pyo3::PyResult;
    use pyo3::exceptions::PyTypeError;
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::Python;

    /// Create a `float32` matrix with the values 0 up to 12 and the shape 3 by 4.
    fn matrix() -> DynValue<'static> {
        let values: Vec<f32> = (0..12).map(|value| value as f32).collect();
        DynValue::F32(
            ArrayD::from_shape_vec(IxDyn(&[3, 4]), values)
                .unwrap()
                .into(),
        )
    }

    /// Create a scalar `i32` index.
    fn index(value: i32) -> DynValue<'static> {
        DynValue::I32(ndarray::arr0(value).into_dyn().into())
    }

    /// Assert that the result is an error of the type `E`.
    fn assert_error<E: pyo3::type_object::PyTypeInfo>(result: PyResult<impl std::fmt::Debug>) {
        Python::initialize();
        Python::attach(|py| {
            assert!(result.unwrap_err().is_instance_of::<E>(py));
        });
    }

    /// The `slice` primitive reads a part with a stride.
    #[test]
    fn slice_reads_part_with_stride() {
        let slice = StaticSlice {
            start_indices: Box::new([0, 1]),
            limit_indices: Box::new([3, 4]),
            strides: Some(Box::new([2, 2])),
        };
        let result = slice.evaluate(&matrix()).unwrap();
        assert_value_eq!(result, F32, array![[1.0f32, 3.0], [9.0, 11.0]].into_dyn());
    }

    /// The `slice` primitive raises a `ValueError` for bounds with the wrong length.
    #[test]
    fn slice_rejects_wrong_bound_count() {
        for (start_indices, limit_indices, strides) in [
            (vec![0], vec![3, 4], None),
            (vec![0, 0], vec![3], None),
            (vec![0, 0], vec![3, 4], Some(vec![1])),
        ] {
            let slice = StaticSlice {
                start_indices: start_indices.into_boxed_slice(),
                limit_indices: limit_indices.into_boxed_slice(),
                strides: strides.map(Vec::into_boxed_slice),
            };
            assert_error::<PyValueError>(slice.evaluate(&matrix()));
        }
    }

    /// The `slice` primitive raises a `ValueError` for bounds outside the operand and for a stride
    /// of zero.
    #[test]
    fn slice_rejects_invalid_bounds() {
        for (start, limit, stride) in [(2, 1, 1), (0, 5, 1), (0, 2, 0)] {
            let slice = StaticSlice {
                start_indices: Box::new([0, start]),
                limit_indices: Box::new([3, limit]),
                strides: Some(Box::new([1, stride])),
            };
            assert_error::<PyValueError>(slice.evaluate(&matrix()));
        }
    }

    /// The `split` primitive cuts a matrix into parts, including a part of size zero.
    #[test]
    fn split_cuts_parts() {
        let split = Split {
            sizes: Box::new([1, 0, 3]),
            axis: 1,
        };
        assert_eq!(split.output_count(), 3);
        let parts = split.evaluate(&matrix()).unwrap();
        assert_eq!(parts[1].shape(), &[3, 0]);
        assert_value_eq!(
            parts[2],
            F32,
            array![[1.0f32, 2.0, 3.0], [5.0, 6.0, 7.0], [9.0, 10.0, 11.0]].into_dyn()
        );
    }

    /// The `split` primitive raises a `ValueError` for an axis that does not exist and for sizes
    /// whose sum is not the axis size.
    #[test]
    fn split_rejects_invalid_parameters() {
        let missing_axis = Split {
            sizes: Box::new([4]),
            axis: 2,
        };
        assert_error::<PyValueError>(missing_axis.evaluate(&matrix()));
        let wrong_sum = Split {
            sizes: Box::new([1, 2]),
            axis: 1,
        };
        assert_error::<PyValueError>(wrong_sum.evaluate(&matrix()));
    }

    /// The `dynamic_slice` primitive clamps the start indices into the operand.
    #[test]
    fn dynamic_slice_clamps_start_indices() {
        let slice = DynamicSlice {
            slice_sizes: Box::new([2, 2]),
        };
        let inputs = [matrix(), index(-3), index(9)];
        let result = slice.evaluate(&inputs).unwrap();
        assert_value_eq!(result, F32, array![[2.0f32, 3.0], [6.0, 7.0]].into_dyn());
    }

    /// The `dynamic_slice` primitive raises a `ValueError` for a missing operand, a wrong number of
    /// indices and a slice that is larger than the operand.
    #[test]
    fn dynamic_slice_rejects_invalid_input() {
        let slice = DynamicSlice {
            slice_sizes: Box::new([2, 2]),
        };
        assert_error::<PyValueError>(slice.evaluate(&[]));
        assert_error::<PyValueError>(slice.evaluate(&[matrix(), index(0)]));
        let too_large = DynamicSlice {
            slice_sizes: Box::new([2, 5]),
        };
        assert_error::<PyValueError>(too_large.evaluate(&[matrix(), index(0), index(0)]));
    }

    /// The start indices of every integer dtype are read, and other dtypes raise a `TypeError`.
    #[test]
    fn dynamic_slice_reads_each_index_dtype() {
        let slice = DynamicSlice {
            slice_sizes: Box::new([1, 1]),
        };
        let indices = [
            DynValue::I8(ndarray::arr0(1i8).into_dyn().into()),
            DynValue::I16(ndarray::arr0(1i16).into_dyn().into()),
            DynValue::I64(ndarray::arr0(1i64).into_dyn().into()),
            DynValue::U8(ndarray::arr0(1u8).into_dyn().into()),
            DynValue::U16(ndarray::arr0(1u16).into_dyn().into()),
            DynValue::U32(ndarray::arr0(1u32).into_dyn().into()),
            DynValue::U64(ndarray::arr0(1u64).into_dyn().into()),
        ];
        for index_value in indices {
            let inputs = [
                matrix(),
                index_value.view().into_owned(),
                index_value.into_owned(),
            ];
            let result = slice.evaluate(&inputs).unwrap();
            assert_value_eq!(result, F32, array![[5.0f32]].into_dyn());
        }
        let huge = DynValue::U64(ndarray::arr0(u64::MAX).into_dyn().into());
        let inputs = [matrix(), huge.view().into_owned(), huge.into_owned()];
        let result = slice.evaluate(&inputs).unwrap();
        assert_value_eq!(result, F32, array![[11.0f32]].into_dyn());
        for bad_index in [
            DynValue::Bool(ndarray::arr0(true).into_dyn().into()),
            DynValue::F32(ndarray::arr0(1.0f32).into_dyn().into()),
        ] {
            assert_error::<PyTypeError>(slice.evaluate(&[matrix(), bad_index, index(0)]));
        }
    }

    /// The `dynamic_slice` primitive raises a `ValueError` for a start index that is not a
    /// scalar.
    #[test]
    fn dynamic_slice_rejects_non_scalar_index() {
        let slice = DynamicSlice {
            slice_sizes: Box::new([1, 1]),
        };
        let vector = DynValue::I32(array![1, 2].into_dyn().into());
        assert_error::<PyValueError>(slice.evaluate(&[matrix(), vector, index(0)]));
    }

    /// The `dynamic_update_slice` primitive replaces a part and clamps the start indices.
    #[test]
    fn dynamic_update_slice_replaces_part() {
        let update = DynValue::F32(array![[-1.0f32, -2.0]].into_dyn().into());
        let inputs = [matrix(), update, index(2), index(10)];
        let result = DynamicUpdateSlice.evaluate(&inputs).unwrap();
        assert_value_eq!(
            result,
            F32,
            array![
                [0.0f32, 1.0, 2.0, 3.0],
                [4.0, 5.0, 6.0, 7.0],
                [8.0, 9.0, -1.0, -2.0]
            ]
            .into_dyn()
        );
    }

    /// The `dynamic_update_slice` primitive raises errors for missing operands, mismatched dtypes
    /// and an update that is larger than the operand.
    #[test]
    fn dynamic_update_slice_rejects_invalid_input() {
        assert_error::<PyValueError>(DynamicUpdateSlice.evaluate(&[matrix()]));
        let integer_update = DynValue::I32(array![[1, 2]].into_dyn().into());
        assert_error::<PyTypeError>(DynamicUpdateSlice.evaluate(&[
            matrix(),
            integer_update,
            index(0),
            index(0),
        ]));
        let large_update = DynValue::F32(ArrayD::zeros(IxDyn(&[4, 4])).into());
        assert_error::<PyValueError>(DynamicUpdateSlice.evaluate(&[
            matrix(),
            large_update,
            index(0),
            index(0),
        ]));
    }
}
