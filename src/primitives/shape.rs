//! The primitives that change the shape of an array without a change to its values.
//!
//! These primitives move or repeat elements, and work the same way for every dtype.

use ndarray::{ArrayD, CowArray, IxDyn};
use pyo3::{PyResult, exceptions::PyValueError, prelude::*, types::PyDict};

use crate::dtype::{DynValue, dispatch_all};
use crate::parse::parse_parameter;

/// The `broadcast_in_dim` primitive, which inserts axes and repeats elements along them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BroadcastInDim {
    /// The shape of the result.
    pub shape: Box<[usize]>,
    /// The output axis for each input axis.
    pub broadcast_dimensions: Box<[usize]>,
}

impl BroadcastInDim {
    /// Read the `shape` and `broadcast_dimensions` parameters. The `sharding` parameter does not
    /// change the values of the result and is ignored.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        let shape: Vec<usize> = parse_parameter(parameters, "shape")?;
        let broadcast_dimensions: Vec<usize> = parse_parameter(parameters, "broadcast_dimensions")?;
        Ok(BroadcastInDim {
            shape: shape.into_boxed_slice(),
            broadcast_dimensions: broadcast_dimensions.into_boxed_slice(),
        })
    }

    /// Broadcast `value` to the result shape.
    pub fn evaluate<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        dispatch_all!(value, |array| broadcast_in_dim(
            array,
            &self.shape,
            &self.broadcast_dimensions
        ))
    }
}

/// Broadcast an array to a new shape following the `broadcast_in_dim` primitive. Each axis `i` of
/// the input is placed at output axis `broadcast_dimensions[i]`, with size-1 axes inserted
/// everywhere else. The result is then broadcast to `shape`.
fn broadcast_in_dim<T>(
    array: &CowArray<T, IxDyn>,
    shape: &[usize],
    broadcast_dimensions: &[usize],
) -> PyResult<ArrayD<T>>
where
    T: Clone,
{
    // Build an intermediate shape of the output rank, carrying each input axis size at its target
    // output position and a size of 1 everywhere else.
    let mut intermediate_shape = vec![1usize; shape.len()];
    for (input_axis, &output_axis) in broadcast_dimensions.iter().enumerate() {
        intermediate_shape[output_axis] = array.shape()[input_axis];
    }

    // Reshape the input to the intermediate shape and then broadcast it to the requested output
    // shape. The reshape only inserts size-1 axes, so the number of elements is unchanged.
    let reshaped = array
        .to_shape(IxDyn(&intermediate_shape))
        .map_err(|error| {
            PyValueError::new_err(format!(
                "`broadcast_in_dim` could not reshape an array of shape {:?} to {:?}: {}.",
                array.shape(),
                intermediate_shape,
                error
            ))
        })?;
    let broadcasted = reshaped.broadcast(IxDyn(shape)).ok_or_else(|| {
        PyValueError::new_err(format!(
            "`broadcast_in_dim` could not broadcast the shape {:?} to {:?}.",
            intermediate_shape, shape
        ))
    })?;
    Ok(broadcasted.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::assert_value_eq;
    use ndarray::array;

    /// The `broadcast_in_dim` primitive repeats a vector along a new leading axis.
    #[test]
    fn broadcast_in_dim_repeats_vector_along_new_axis() {
        let broadcast = BroadcastInDim {
            shape: Box::new([2, 3]),
            broadcast_dimensions: Box::new([1]),
        };
        let value = DynValue::F32(array![1.0, 2.0, 3.0].into_dyn().into());
        let result = broadcast.evaluate(&value).unwrap();
        assert_value_eq!(
            result,
            F32,
            array![[1.0f32, 2.0, 3.0], [1.0, 2.0, 3.0]].into_dyn()
        );
    }

    /// The `broadcast_in_dim` primitive raises a `ValueError` for an input that does not
    /// broadcast to the result shape.
    #[test]
    fn broadcast_in_dim_rejects_non_broadcastable_input() {
        Python::initialize();
        Python::attach(|py| {
            let broadcast = BroadcastInDim {
                shape: Box::new([3]),
                broadcast_dimensions: Box::new([0]),
            };
            let value = DynValue::F32(array![1.0, 2.0].into_dyn().into());
            let error = broadcast.evaluate(&value).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }

    /// The `broadcast_in_dim` primitive raises a `ValueError` when two input axes map to the same
    /// output axis.
    #[test]
    fn broadcast_in_dim_rejects_repeated_broadcast_dimensions() {
        Python::initialize();
        Python::attach(|py| {
            let broadcast = BroadcastInDim {
                shape: Box::new([3, 4]),
                broadcast_dimensions: Box::new([0, 0]),
            };
            let value = DynValue::F32(array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]].into_dyn().into());
            let error = broadcast.evaluate(&value).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }
}
