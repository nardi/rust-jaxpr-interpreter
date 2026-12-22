//! The primitives that change the shape of an array without a change to its values.
//!
//! These primitives move or repeat elements, and work the same way for every dtype. Each of them
//! copies its input into a new array with the standard (row-major) layout.

use ndarray::{ArrayD, Axis, CowArray, IxDyn};
use pyo3::{PyResult, exceptions::PyValueError, prelude::*, types::PyDict};

use super::{copy_to_standard_layout, create_invalid_parameter_error};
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

/// The `reshape` primitive, which changes the shape of an array and keeps the row-major order of
/// the elements.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reshape {
    /// The shape of the result.
    pub new_sizes: Box<[usize]>,
    /// The permutation that the primitive applies to the axes before the reshape, if any.
    pub dimensions: Option<Box<[usize]>>,
}

impl Reshape {
    /// Read the `new_sizes` and `dimensions` parameters. The `sharding` parameter does not change
    /// the values of the result and is ignored.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        let new_sizes: Vec<usize> = parse_parameter(parameters, "new_sizes")?;
        let dimensions: Option<Vec<usize>> = parse_parameter(parameters, "dimensions")?;
        Ok(Reshape {
            new_sizes: new_sizes.into_boxed_slice(),
            dimensions: dimensions.map(Vec::into_boxed_slice),
        })
    }

    /// Reshape `value` to the new shape.
    pub fn evaluate<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        dispatch_all!(value, |array| reshape(
            array,
            &self.new_sizes,
            self.dimensions.as_deref()
        ))
    }
}

/// Reshape an array to `new_sizes`. When `dimensions` is set, the axes are permuted first.
fn reshape<T>(
    array: &CowArray<T, IxDyn>,
    new_sizes: &[usize],
    dimensions: Option<&[usize]>,
) -> PyResult<ArrayD<T>>
where
    T: Clone,
{
    let mut source = array.view();
    if let Some(permutation) = dimensions {
        check_permutation("reshape", permutation, array.ndim())?;
        source = source.permuted_axes(IxDyn(permutation));
    }
    // The conversion copies the elements in row-major order if the view is not contiguous.
    let reshaped = source.to_shape(IxDyn(new_sizes)).map_err(|error| {
        create_invalid_parameter_error(
            "reshape",
            format!(
                "An array of shape {:?} cannot be reshaped to {:?}: {}.",
                array.shape(),
                new_sizes,
                error
            ),
        )
    })?;
    Ok(reshaped.into_owned())
}

/// The `squeeze` primitive, which removes axes of size 1.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Squeeze {
    /// The axes to remove.
    pub dimensions: Box<[usize]>,
}

impl Squeeze {
    /// Read the `dimensions` parameter.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        let dimensions: Vec<usize> = parse_parameter(parameters, "dimensions")?;
        Ok(Squeeze {
            dimensions: dimensions.into_boxed_slice(),
        })
    }

    /// Remove the axes from `value`.
    pub fn evaluate<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        dispatch_all!(value, |array| squeeze(array, &self.dimensions))
    }
}

/// Remove the axes in `dimensions` from an array. Each of these axes must have the size 1.
fn squeeze<T>(array: &CowArray<T, IxDyn>, dimensions: &[usize]) -> PyResult<ArrayD<T>>
where
    T: Clone,
{
    let mut new_shape = Vec::with_capacity(array.ndim());
    for (axis, &size) in array.shape().iter().enumerate() {
        if dimensions.contains(&axis) {
            if size != 1 {
                return Err(create_invalid_parameter_error(
                    "squeeze",
                    format!("Axis {axis} has the size {size} and cannot be removed."),
                ));
            }
        } else {
            new_shape.push(size);
        }
    }
    if new_shape.len() + dimensions.len() != array.ndim() {
        return Err(create_invalid_parameter_error(
            "squeeze",
            format!(
                "The axes {:?} are not distinct axes of an array of shape {:?}.",
                dimensions,
                array.shape()
            ),
        ));
    }
    reshape(array, &new_shape, None)
}

/// The `transpose` primitive, which permutes the axes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Transpose {
    /// The input axis for each output axis.
    pub permutation: Box<[usize]>,
}

impl Transpose {
    /// Read the `permutation` parameter.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        let permutation: Vec<usize> = parse_parameter(parameters, "permutation")?;
        Ok(Transpose {
            permutation: permutation.into_boxed_slice(),
        })
    }

    /// Permute the axes of `value`.
    pub fn evaluate<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        dispatch_all!(value, |array| transpose(array, &self.permutation))
    }
}

/// Permute the axes of an array. Output axis `i` is input axis `permutation[i]`.
fn transpose<T>(array: &CowArray<T, IxDyn>, permutation: &[usize]) -> PyResult<ArrayD<T>>
where
    T: Clone,
{
    check_permutation("transpose", permutation, array.ndim())?;
    let permuted = array.view().permuted_axes(IxDyn(permutation));
    Ok(copy_to_standard_layout(permuted))
}

/// Check that `permutation` contains each of the numbers from 0 up to `ndim` exactly once.
fn check_permutation(primitive: &str, permutation: &[usize], ndim: usize) -> PyResult<()> {
    let mut seen = vec![false; ndim];
    for &axis in permutation {
        if axis < ndim {
            seen[axis] = true;
        }
    }
    if permutation.len() != ndim || !seen.iter().all(|&axis_seen| axis_seen) {
        return Err(create_invalid_parameter_error(
            primitive,
            format!("{permutation:?} is not a permutation of the {ndim} axes of the operand."),
        ));
    }
    Ok(())
}

/// The `rev` primitive, which reverses the order of the elements along some axes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reverse {
    /// The axes to reverse.
    pub dimensions: Box<[usize]>,
}

impl Reverse {
    /// Read the `dimensions` parameter.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        let dimensions: Vec<usize> = parse_parameter(parameters, "dimensions")?;
        Ok(Reverse {
            dimensions: dimensions.into_boxed_slice(),
        })
    }

    /// Reverse the axes of `value`.
    pub fn evaluate<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        dispatch_all!(value, |array| reverse(array, &self.dimensions))
    }
}

/// Reverse the order of the elements along each axis in `dimensions`.
fn reverse<T>(array: &CowArray<T, IxDyn>, dimensions: &[usize]) -> PyResult<ArrayD<T>>
where
    T: Clone,
{
    let mut reversed = array.view();
    for &axis in dimensions {
        if axis >= array.ndim() {
            return Err(create_invalid_parameter_error(
                "rev",
                format!("The axis {axis} is not an axis of the operand."),
            ));
        }
        reversed.invert_axis(Axis(axis));
    }
    Ok(copy_to_standard_layout(reversed))
}

/// The `tile` primitive, which repeats an array along each axis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tile {
    /// The number of repetitions for each axis.
    pub repetitions: Box<[usize]>,
}

impl Tile {
    /// Read the `reps` parameter.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        let repetitions: Vec<usize> = parse_parameter(parameters, "reps")?;
        Ok(Tile {
            repetitions: repetitions.into_boxed_slice(),
        })
    }

    /// Repeat `value` along each axis.
    pub fn evaluate<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        dispatch_all!(value, |array| tile(array, &self.repetitions))
    }
}

/// Repeat an array `repetitions[i]` times along axis `i`. The output element at index `j` is the
/// input element at index `j` modulo the axis size.
fn tile<T: Clone>(array: &CowArray<T, IxDyn>, repetitions: &[usize]) -> PyResult<ArrayD<T>> {
    if repetitions.len() != array.ndim() {
        return Err(create_invalid_parameter_error(
            "tile",
            format!(
                "The {} repetition counts do not match the {} axes of the operand.",
                repetitions.len(),
                array.ndim()
            ),
        ));
    }
    // Insert an axis of size 1 before each axis. The new axis is broadcast to the number of
    // repetitions and then merged with its neighbor, which repeats the whole axis.
    let mut separated_shape = Vec::with_capacity(2 * repetitions.len());
    let mut broadcast_shape = Vec::with_capacity(2 * repetitions.len());
    let mut result_shape = Vec::with_capacity(repetitions.len());
    for (&size, &repetition_count) in array.shape().iter().zip(repetitions) {
        separated_shape.extend([1, size]);
        broadcast_shape.extend([repetition_count, size]);
        result_shape.push(repetition_count * size);
    }
    let separated = reshape(array, &separated_shape, None)?;
    let broadcasted = separated
        .broadcast(IxDyn(&broadcast_shape))
        .expect("An axis of size 1 broadcasts to any size.");
    reshape(&CowArray::from(broadcasted), &result_shape, None)
}

#[cfg(test)]
mod tests {
    //! Tests for the primitives that change the shape of an array.

    use super::{BroadcastInDim, Reshape, Reverse, Squeeze, Tile, Transpose};
    use crate::dtype::DynValue;
    use crate::dtype::assert_value_eq;
    use ndarray::array;
    use ndarray::{ArrayD, IxDyn};
    use pyo3::PyResult;
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::Python;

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

    /// Return a vector of `float32` values as a `DynValue` of the given shape.
    fn float_value(shape: &[usize], count: usize) -> DynValue<'static> {
        let values: Vec<f32> = (0..count).map(|value| value as f32).collect();
        DynValue::F32(ArrayD::from_shape_vec(IxDyn(shape), values).unwrap().into())
    }

    /// Assert that the evaluation raised a `ValueError`.
    fn assert_value_error(result: PyResult<DynValue>) {
        Python::initialize();
        Python::attach(|py| {
            assert!(result.unwrap_err().is_instance_of::<PyValueError>(py));
        });
    }

    /// The `reshape` primitive reorders the elements when `dimensions` is set.
    #[test]
    fn reshape_permutes_axes_before_reshape() {
        let reshape = Reshape {
            new_sizes: Box::new([3, 2]),
            dimensions: Some(Box::new([1, 0])),
        };
        let result = reshape.evaluate(&float_value(&[2, 3], 6)).unwrap();
        assert_value_eq!(
            result,
            F32,
            array![[0.0f32, 3.0], [1.0, 4.0], [2.0, 5.0]].into_dyn()
        );
    }

    /// The `reshape` primitive raises a `ValueError` when the element count changes.
    #[test]
    fn reshape_rejects_different_element_count() {
        let reshape = Reshape {
            new_sizes: Box::new([4]),
            dimensions: None,
        };
        assert_value_error(reshape.evaluate(&float_value(&[2, 3], 6)));
    }

    /// The `reshape` primitive raises a `ValueError` when `dimensions` is not a permutation.
    #[test]
    fn reshape_rejects_invalid_dimensions() {
        let reshape = Reshape {
            new_sizes: Box::new([6]),
            dimensions: Some(Box::new([0, 0])),
        };
        assert_value_error(reshape.evaluate(&float_value(&[2, 3], 6)));
    }

    /// The `squeeze` primitive removes axes of size 1.
    #[test]
    fn squeeze_removes_axes_of_size_one() {
        let squeeze = Squeeze {
            dimensions: Box::new([0, 2]),
        };
        let result = squeeze.evaluate(&float_value(&[1, 2, 1], 2)).unwrap();
        assert_value_eq!(result, F32, array![0.0f32, 1.0].into_dyn());
    }

    /// The `squeeze` primitive raises a `ValueError` for an axis that is not of size 1.
    #[test]
    fn squeeze_rejects_axis_of_other_size() {
        let squeeze = Squeeze {
            dimensions: Box::new([1]),
        };
        assert_value_error(squeeze.evaluate(&float_value(&[1, 2], 2)));
    }

    /// The `squeeze` primitive raises a `ValueError` for an axis that does not exist.
    #[test]
    fn squeeze_rejects_missing_axis() {
        let squeeze = Squeeze {
            dimensions: Box::new([5]),
        };
        assert_value_error(squeeze.evaluate(&float_value(&[1, 2], 2)));
    }

    /// The `transpose` primitive raises a `ValueError` for a permutation that has the wrong length
    /// or repeats an axis.
    #[test]
    fn transpose_rejects_invalid_permutation() {
        for permutation in [vec![0], vec![0, 0], vec![0, 2]] {
            let transpose = Transpose {
                permutation: permutation.into_boxed_slice(),
            };
            assert_value_error(transpose.evaluate(&float_value(&[2, 3], 6)));
        }
    }

    /// The `transpose` primitive swaps the axes of a matrix.
    #[test]
    fn transpose_swaps_axes() {
        let transpose = Transpose {
            permutation: Box::new([1, 0]),
        };
        let result = transpose.evaluate(&float_value(&[2, 2], 4)).unwrap();
        assert_value_eq!(result, F32, array![[0.0f32, 2.0], [1.0, 3.0]].into_dyn());
    }

    /// The `rev` primitive reverses the chosen axes.
    #[test]
    fn rev_reverses_axes() {
        let reverse = Reverse {
            dimensions: Box::new([1]),
        };
        let result = reverse.evaluate(&float_value(&[2, 2], 4)).unwrap();
        assert_value_eq!(result, F32, array![[1.0f32, 0.0], [3.0, 2.0]].into_dyn());
    }

    /// The `rev` primitive raises a `ValueError` for an axis that does not exist.
    #[test]
    fn rev_rejects_missing_axis() {
        let reverse = Reverse {
            dimensions: Box::new([2]),
        };
        assert_value_error(reverse.evaluate(&float_value(&[2, 2], 4)));
    }

    /// The `tile` primitive repeats a matrix along both axes.
    #[test]
    fn tile_repeats_along_axes() {
        let tile = Tile {
            repetitions: Box::new([1, 2]),
        };
        let result = tile.evaluate(&float_value(&[2, 2], 4)).unwrap();
        assert_value_eq!(
            result,
            F32,
            array![[0.0f32, 1.0, 0.0, 1.0], [2.0, 3.0, 2.0, 3.0]].into_dyn()
        );
    }

    /// The `tile` primitive raises a `ValueError` when the repetition count has the wrong length.
    #[test]
    fn tile_rejects_wrong_number_of_repetitions() {
        let tile = Tile {
            repetitions: Box::new([2]),
        };
        assert_value_error(tile.evaluate(&float_value(&[2, 2], 4)));
    }
}
