//! The `argmax` and `argmin` primitives, which return the position of an extreme element.
//!
//! The module is separate from the other reductions because the result dtype is an index type. It
//! does not depend on the operand dtype.

use ndarray::{ArrayD, Axis, CowArray, IxDyn, Zip};
use pyo3::{PyResult, exceptions::PyTypeError, prelude::*, types::PyDict};

use super::conversion::ConvertElementType;
use super::create_invalid_parameter_error;
use super::reduction::fold_chunked;
use crate::dtype::{DType, DynValue, create_unsupported_dtype_error};
use crate::parse::parse_parameter;

/// The extreme that an `ArgReduction` searches for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArgOperation {
    Max,
    Min,
}

/// The `argmax` and `argmin` primitives.
///
/// If the lane contains a NaN, the result is the position of the first NaN. Otherwise the result
/// is the position of the first element that has the extreme value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArgReduction {
    /// Whether the primitive searches for the maximum or the minimum.
    pub operation: ArgOperation,
    /// The axis to search, which is removed from the result.
    pub axis: usize,
    /// The integer dtype of the result.
    pub index_dtype: DType,
}

impl ArgReduction {
    /// Map a primitive name to an `ArgReduction`, or return `None` for a name of another family.
    pub fn parse(name: &str, parameters: &Bound<'_, PyDict>) -> PyResult<Option<Self>> {
        let operation = match name {
            "argmax" => ArgOperation::Max,
            "argmin" => ArgOperation::Min,
            _ => return Ok(None),
        };
        let axes: Vec<usize> = parse_parameter(parameters, "axes")?;
        let [axis] = axes[..] else {
            return Err(create_invalid_parameter_error(
                name,
                format!("The primitive searches exactly one axis, but it received {axes:?}."),
            ));
        };
        let index_dtype: DType = parse_parameter(parameters, "index_dtype")?;
        if !index_dtype.is_integer() {
            return Err(PyTypeError::new_err(format!(
                "The primitive `{name}` requires an integer index dtype, but it received `{}`.",
                index_dtype.name()
            )));
        }
        Ok(Some(ArgReduction {
            operation,
            axis,
            index_dtype,
        }))
    }

    /// Return the JAX name of the primitive, for error messages.
    pub fn name(&self) -> &'static str {
        match self.operation {
            ArgOperation::Max => "argmax",
            ArgOperation::Min => "argmin",
        }
    }

    /// Return the positions of the extreme elements along the axis.
    pub fn evaluate<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        let name = self.name();
        let shape = value.shape();
        if self.axis >= shape.len() || shape[self.axis] == 0 {
            return Err(create_invalid_parameter_error(
                name,
                format!(
                    "The axis {} must exist in the shape {:?} and have a size above zero.",
                    self.axis, shape
                ),
            ));
        }
        let axis = self.axis;
        let operation = self.operation;
        let positions = match value {
            DynValue::Bool(array) => find_extreme(array, axis, operation),
            DynValue::I8(array) => find_extreme(array, axis, operation),
            DynValue::I16(array) => find_extreme(array, axis, operation),
            DynValue::I32(array) => find_extreme(array, axis, operation),
            DynValue::I64(array) => find_extreme(array, axis, operation),
            DynValue::U8(array) => find_extreme(array, axis, operation),
            DynValue::U16(array) => find_extreme(array, axis, operation),
            DynValue::U32(array) => find_extreme(array, axis, operation),
            DynValue::U64(array) => find_extreme(array, axis, operation),
            DynValue::F16(array) => find_extreme(array, axis, operation),
            DynValue::BF16(array) => find_extreme(array, axis, operation),
            DynValue::C64(_) | DynValue::C128(_) => {
                let name = match operation {
                    ArgOperation::Max => "argmax",
                    ArgOperation::Min => "argmin",
                };
                return Err(create_unsupported_dtype_error(name, value));
            }
            DynValue::F32(array) => find_extreme(array, axis, operation),
            DynValue::F64(array) => find_extreme(array, axis, operation),
        };
        Ok(ConvertElementType {
            new_dtype: self.index_dtype,
        }
        .evaluate(&DynValue::I64(positions.into())))
    }
}

/// Return whether a value is unordered with itself, which is the case for a floating point NaN
/// and for no other value.
fn is_unordered<T: PartialOrd>(value: T) -> bool {
    value.partial_cmp(&value).is_none()
}

/// Return whether `candidate` is preferred over `current` for an operation. A NaN is preferred to
/// every value that is not a NaN, and no value is preferred to a NaN. Equal values are not
/// preferred, so the first of them is returned.
fn is_preferred<T: Copy + PartialOrd>(operation: ArgOperation, candidate: T, current: T) -> bool {
    if is_unordered(current) {
        return false;
    }
    is_unordered(candidate)
        || match operation {
            ArgOperation::Max => candidate > current,
            ArgOperation::Min => candidate < current,
        }
}

/// Find the position of the extreme element in each lane along an axis. A lane that contains a
/// NaN ends at its first NaN.
pub(crate) fn find_extreme<T>(
    array: &CowArray<T, IxDyn>,
    axis: usize,
    operation: ArgOperation,
) -> ArrayD<i64>
where
    T: Copy + PartialOrd,
{
    if axis + 1 == array.ndim() {
        return array.map_axis(Axis(axis), |lane| match lane.as_slice() {
            Some(slice) => find_extreme_in_slice(slice, operation),
            None => find_extreme_in_slice(&lane.to_vec(), operation),
        });
    }
    // The elements along an axis that is not the last are far apart in memory. The loop therefore
    // compares whole slices of the other axes, which reads the memory in order and vectorizes.
    let mut best = array.index_axis(Axis(axis), 0).to_owned();
    let mut positions = ArrayD::<i64>::zeros(best.raw_dim());
    for (index, slice) in array.axis_iter(Axis(axis)).enumerate().skip(1) {
        Zip::from(&mut best)
            .and(&mut positions)
            .and(&slice)
            .for_each(|value, position, &candidate| {
                if is_preferred(operation, candidate, *value) {
                    *value = candidate;
                    *position = index as i64;
                }
            });
    }
    positions
}

/// Find the position of the extreme element in a non-empty slice. The search for the extreme
/// value uses independent accumulators, and a second pass finds the first position of that value.
fn find_extreme_in_slice<T: Copy + PartialOrd>(lane: &[T], operation: ArgOperation) -> i64 {
    let extreme = fold_chunked(lane, lane[0], &|current, candidate| {
        if is_preferred(operation, candidate, current) {
            candidate
        } else {
            current
        }
    });
    let position = if is_unordered(extreme) {
        lane.iter().position(|&element| is_unordered(element))
    } else {
        lane.iter().position(|&element| element == extreme)
    };
    position.expect("The extreme value is an element of the lane.") as i64
}

#[cfg(test)]
mod tests {
    //! Tests for the `argmax` and `argmin` primitives.

    use super::{ArgOperation, ArgReduction, find_extreme};
    use crate::dtype::assert_value_eq;
    use crate::dtype::{DType, DynValue};
    use ndarray::array;
    use ndarray::{ArrayD, CowArray, IxDyn};
    use pyo3::exceptions::PyTypeError;
    use pyo3::prelude::{Bound, PyDictMethods, Python};
    use pyo3::types::PyDict;

    /// Create the parameters of an `argmax` equation.
    fn argmax_parameters<'py>(
        py: Python<'py>,
        axes: Vec<usize>,
        index_dtype: &str,
    ) -> Bound<'py, PyDict> {
        let parameters = PyDict::new(py);
        parameters.set_item("axes", axes).unwrap();
        parameters.set_item("index_dtype", index_dtype).unwrap();
        parameters
    }

    /// The `parse` method returns `None` for a name of another primitive family.
    #[test]
    fn parse_ignores_other_primitives() {
        Python::initialize();
        Python::attach(|py| {
            let parameters = argmax_parameters(py, vec![0], "int32");
            assert_eq!(
                ArgReduction::parse("reduce_max", &parameters).unwrap(),
                None
            );
        });
    }

    /// The `parse` method reads the axis and the index dtype, and `name` returns the JAX name.
    #[test]
    fn parse_reads_axis_and_index_dtype() {
        Python::initialize();
        Python::attach(|py| {
            let parameters = argmax_parameters(py, vec![1], "int32");
            let argmax = ArgReduction::parse("argmax", &parameters).unwrap().unwrap();
            let argmin = ArgReduction::parse("argmin", &parameters).unwrap().unwrap();
            assert_eq!((argmax.axis, argmax.index_dtype), (1, DType::I32));
            assert_eq!((argmax.name(), argmin.name()), ("argmax", "argmin"));
        });
    }

    /// The `parse` method raises a `ValueError` when the primitive searches two axes.
    #[test]
    fn parse_rejects_two_axes() {
        Python::initialize();
        Python::attach(|py| {
            let parameters = argmax_parameters(py, vec![0, 1], "int32");
            let error = ArgReduction::parse("argmax", &parameters).unwrap_err();
            assert!(error.is_instance_of::<pyo3::exceptions::PyValueError>(py));
        });
    }

    /// The `parse` method raises a `TypeError` for a floating point index dtype.
    #[test]
    fn parse_rejects_float_index_dtype() {
        Python::initialize();
        Python::attach(|py| {
            let parameters = argmax_parameters(py, vec![0], "float32");
            let error = ArgReduction::parse("argmax", &parameters).unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }

    /// The `evaluate` method raises a `ValueError` for an axis that the operand does not have.
    #[test]
    fn evaluate_rejects_missing_axis() {
        Python::initialize();
        Python::attach(|py| {
            let reduction = ArgReduction {
                operation: ArgOperation::Max,
                axis: 1,
                index_dtype: DType::I32,
            };
            let value = DynValue::F32(array![1.0f32, 2.0].into_dyn().into());
            let error = reduction.evaluate(&value).unwrap_err();
            assert!(error.is_instance_of::<pyo3::exceptions::PyValueError>(py));
        });
    }

    /// The `evaluate` method raises a `ValueError` for an empty axis, which has no extreme.
    #[test]
    fn evaluate_rejects_empty_axis() {
        Python::initialize();
        Python::attach(|py| {
            let reduction = ArgReduction {
                operation: ArgOperation::Min,
                axis: 0,
                index_dtype: DType::I32,
            };
            let value = DynValue::I32(ArrayD::<i32>::zeros(IxDyn(&[0])).into());
            let error = reduction.evaluate(&value).unwrap_err();
            assert!(error.is_instance_of::<pyo3::exceptions::PyValueError>(py));
        });
    }

    /// The `evaluate` method returns the position of the first NaN, and the first extreme value
    /// if there is no NaN, in the index dtype.
    #[test]
    fn evaluate_returns_first_nan_or_first_extreme() {
        let argmax = ArgReduction {
            operation: ArgOperation::Max,
            axis: 1,
            index_dtype: DType::U8,
        };
        let value = DynValue::F64(
            array![[1.0, 3.0, 3.0], [1.0, f64::NAN, f64::NAN]]
                .into_dyn()
                .into(),
        );
        let result = argmax.evaluate(&value).unwrap();
        assert_value_eq!(result, U8, array![1u8, 1].into_dyn());
    }

    /// The `evaluate` method searches an axis that is not the last in whole slices.
    #[test]
    fn evaluate_searches_first_axis_of_matrix() {
        let argmin = ArgReduction {
            operation: ArgOperation::Min,
            axis: 0,
            index_dtype: DType::I64,
        };
        let value = DynValue::F32(
            array![[2.0f32, f32::NAN], [1.0, 0.0], [1.0, f32::NAN]]
                .into_dyn()
                .into(),
        );
        let result = argmin.evaluate(&value).unwrap();
        assert_value_eq!(result, I64, array![1i64, 0].into_dyn());
    }

    /// The search along the last axis of a transposed array reads lanes that are not
    /// contiguous in memory.
    #[test]
    fn find_extreme_handles_non_contiguous_lanes() {
        let matrix = array![[1i32, 9], [7, 2], [3, 4]];
        let transposed: CowArray<i32, IxDyn> = matrix.t().into_dyn().into();
        let positions = find_extreme(&transposed, 1, ArgOperation::Max);
        assert_eq!(positions, array![1i64, 0].into_dyn());
    }
}
