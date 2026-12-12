//! The reduction primitives, such as `reduce_sum`, which combine the elements along axes.
//!
//! The reduced axes are removed from the result. A reduction over an empty axis returns the
//! identity element of the operation, for example zero for `reduce_sum`.

use ndarray::{ArrayD, Axis, CowArray, IxDyn};
use pyo3::{PyResult, exceptions::PyTypeError, prelude::*, types::PyDict};

use super::binary::maximum_with_nan;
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
                reduce_axes(array, axes, f32::NEG_INFINITY, maximum_with_nan).into(),
            )),
            (ReductionOperation::Max, DynValue::F64(array)) => Ok(DynValue::F64(
                reduce_axes(array, axes, f64::NEG_INFINITY, maximum_with_nan).into(),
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
