//! The reduction primitives, such as `reduce_sum`, which combine the elements along axes.
//!
//! The reduced axes are removed from the result. A reduction over an empty axis returns the
//! identity element of the operation, for example zero for `reduce_sum`.

use ndarray::{ArrayD, Axis, CowArray, IxDyn};
use pyo3::{PyResult, exceptions::PyTypeError, prelude::*, types::PyDict};

use super::binary::select_maximum;
use crate::dtype::DynValue;
use crate::parse::parse_parameter;

/// The operation that combines the elements in a reduction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReductionOperation {
    Sum,
    Max,
    And,
}

/// A reduction primitive with the axes that it reduces.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reduction {
    /// The operation that combines the elements.
    pub operation: ReductionOperation,
    /// The axes to reduce, which are removed from the result.
    pub axes: Box<[usize]>,
}

impl Reduction {
    /// Map a primitive name to a reduction, or return `None` for a name of another family.
    pub fn parse(name: &str, parameters: &Bound<'_, PyDict>) -> PyResult<Option<Self>> {
        let operation = match name {
            "reduce_sum" => ReductionOperation::Sum,
            "reduce_max" => ReductionOperation::Max,
            "reduce_and" => ReductionOperation::And,
            _ => return Ok(None),
        };
        let axes: Vec<usize> = parse_parameter(parameters, "axes")?;
        Ok(Some(Reduction {
            operation,
            axes: axes.into_boxed_slice(),
        }))
    }

    /// Return the JAX name of the primitive, for error messages.
    pub fn name(&self) -> &'static str {
        match self.operation {
            ReductionOperation::Sum => "reduce_sum",
            ReductionOperation::Max => "reduce_max",
            ReductionOperation::And => "reduce_and",
        }
    }

    /// Reduce `value` over the axes and return the owned result.
    pub fn evaluate<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        let axes = &self.axes;
        match (self.operation, value) {
            (ReductionOperation::Sum, DynValue::I32(array)) => Ok(DynValue::I32(
                reduce_axes(array, axes, 0, |a, b| a + b).into(),
            )),
            (ReductionOperation::Sum, DynValue::I64(array)) => Ok(DynValue::I64(
                reduce_axes(array, axes, 0, |a, b| a + b).into(),
            )),
            (ReductionOperation::Sum, DynValue::F32(array)) => Ok(DynValue::F32(
                reduce_axes(array, axes, 0.0, |a, b| a + b).into(),
            )),
            (ReductionOperation::Sum, DynValue::F64(array)) => Ok(DynValue::F64(
                reduce_axes(array, axes, 0.0, |a, b| a + b).into(),
            )),
            // Integer maxima start from the smallest value of the type. Floating point maxima
            // start from negative infinity and propagate NaN.
            (ReductionOperation::Max, DynValue::I32(array)) => Ok(DynValue::I32(
                reduce_axes(array, axes, i32::MIN, |a, b| a.max(b)).into(),
            )),
            (ReductionOperation::Max, DynValue::I64(array)) => Ok(DynValue::I64(
                reduce_axes(array, axes, i64::MIN, |a, b| a.max(b)).into(),
            )),
            (ReductionOperation::Max, DynValue::F32(array)) => Ok(DynValue::F32(
                reduce_axes(array, axes, f32::NEG_INFINITY, select_maximum).into(),
            )),
            (ReductionOperation::Max, DynValue::F64(array)) => Ok(DynValue::F64(
                reduce_axes(array, axes, f64::NEG_INFINITY, select_maximum).into(),
            )),
            (ReductionOperation::And, DynValue::Bool(array)) => Ok(DynValue::Bool(
                reduce_axes(array, axes, true, |a, b| a && b).into(),
            )),
            (_, other) => Err(PyTypeError::new_err(format!(
                "The primitive `{}` is not supported for dtype `{}`.",
                self.name(),
                other.dtype().name()
            ))),
        }
    }
}

/// Reduce an array over the given axes by repeatedly combining elements, starting from an
/// identity value. The identity is used so that reducing over an empty axis returns it. The
/// reduced axes are removed from the result, matching the JAX reduction primitives.
fn reduce_axes<T>(
    array: &CowArray<T, IxDyn>,
    axes: &[usize],
    identity: T,
    combine: impl Fn(T, T) -> T,
) -> ArrayD<T>
where
    T: Copy,
{
    // Remove axes from highest to lowest, so that removing one does not shift the indices of the
    // axes still to be removed.
    let mut sorted_axes = axes.to_vec();
    sorted_axes.sort_unstable_by(|left, right| right.cmp(left));

    let mut result = array.to_owned();
    for axis in sorted_axes {
        result = result.map_axis(Axis(axis), |lane| {
            lane.iter().copied().fold(identity, |accumulator, element| {
                combine(accumulator, element)
            })
        });
    }
    result
}

#[cfg(test)]
mod tests {
    //! Tests for the reduction primitives.

    use super::*;
    use crate::dtype::assert_value_eq;
    use ndarray::{arr0, array};

    /// The `name` method returns the JAX primitive name of each reduction.
    #[test]
    fn reduction_name_returns_jax_names() {
        let names = [
            ReductionOperation::Sum,
            ReductionOperation::Max,
            ReductionOperation::And,
        ]
        .map(|operation| {
            Reduction {
                operation,
                axes: Box::new([0]),
            }
            .name()
        });
        assert_eq!(names, ["reduce_sum", "reduce_max", "reduce_and"]);
    }

    /// The `reduce_sum` reduction adds the `int64` elements along an axis.
    #[test]
    fn reduce_sum_adds_int64_elements_along_axis() {
        let reduction = Reduction {
            operation: ReductionOperation::Sum,
            axes: Box::new([0]),
        };
        let value = DynValue::I64(array![[1, 2], [3, 4]].into_dyn().into());
        let result = reduction.evaluate(&value).unwrap();
        assert_value_eq!(result, I64, array![4, 6].into_dyn());
    }

    /// The `reduce_sum` reduction adds all `float64` elements of a vector to a scalar.
    #[test]
    fn reduce_sum_adds_float64_elements() {
        let reduction = Reduction {
            operation: ReductionOperation::Sum,
            axes: Box::new([0]),
        };
        let value = DynValue::F64(array![1.5, 2.5].into_dyn().into());
        let result = reduction.evaluate(&value).unwrap();
        assert_value_eq!(result, F64, arr0(4.0).into_dyn());
    }

    /// The `reduce_max` reduction takes the largest `int64` element along an axis.
    #[test]
    fn reduce_max_takes_largest_int64_element() {
        let reduction = Reduction {
            operation: ReductionOperation::Max,
            axes: Box::new([1]),
        };
        let value = DynValue::I64(array![[1, 7], [3, 2]].into_dyn().into());
        let result = reduction.evaluate(&value).unwrap();
        assert_value_eq!(result, I64, array![7, 3].into_dyn());
    }

    /// The `reduce_max` reduction returns NaN when a reduced `float64` element is NaN.
    #[test]
    fn reduce_max_propagates_nan_for_float64() {
        let reduction = Reduction {
            operation: ReductionOperation::Max,
            axes: Box::new([0]),
        };
        let value = DynValue::F64(array![1.0, f64::NAN, 2.0].into_dyn().into());
        let result = reduction.evaluate(&value).unwrap();
        assert!(matches!(
            &result,
            DynValue::F64(array) if array.iter().map(|element| element.is_nan()).eq([true])
        ));
    }

    /// The `reduce_sum` reduction raises a `TypeError` for a boolean array.
    #[test]
    fn reduce_sum_rejects_boolean_array() {
        Python::initialize();
        Python::attach(|py| {
            let reduction = Reduction {
                operation: ReductionOperation::Sum,
                axes: Box::new([0]),
            };
            let value = DynValue::Bool(array![true, false].into_dyn().into());
            let error = reduction.evaluate(&value).unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }
}
