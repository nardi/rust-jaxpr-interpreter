//! The primitives `lu` and `lu_pivots_to_permutation`, which use row pivoting.

use ndarray::{ArrayD, IxDyn};
use pyo3::{PyResult, prelude::*, types::PyDict};

use super::create_invalid_parameter_error;
use super::matrix::{MatrixStack, Real, use_sequential_decompositions};
use crate::dtype::{DynValue, create_unsupported_dtype_error};
use crate::parse::parse_parameter;

/// The `lu` primitive, which factors each matrix as `P A = L U` with partial pivoting.
///
/// The outputs are the packed factors, the row interchanges and the permutation.
///
/// The packed factors have `U` on and above the diagonal and `L` below the diagonal. The diagonal
/// of `L` is 1 and is not stored. The interchange `pivots[i]` is the row that was swapped with row
/// `i` at step `i`. The permutation `p` satisfies `A[p] = L U`. The primitive does not raise an
/// error for a singular matrix. The results for a matrix that contains NaN are not specified.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lu;

impl Lu {
    /// Factor each matrix in the last two dimensions of the operand.
    pub fn evaluate<'r>(&self, operand: &DynValue) -> PyResult<Vec<DynValue<'r>>> {
        match operand {
            DynValue::F32(array) => {
                let (packed, pivots, permutation) = factor_stack(array)?;
                Ok(vec![
                    DynValue::F32(packed.into()),
                    DynValue::I32(pivots.into()),
                    DynValue::I32(permutation.into()),
                ])
            }
            DynValue::F64(array) => {
                let (packed, pivots, permutation) = factor_stack(array)?;
                Ok(vec![
                    DynValue::F64(packed.into()),
                    DynValue::I32(pivots.into()),
                    DynValue::I32(permutation.into()),
                ])
            }
            other => Err(create_unsupported_dtype_error("lu", other)),
        }
    }
}

/// Apply the row interchanges in order to the identity permutation of the given size.
fn convert_pivots_to_permutation(pivots: &[i32], size: usize) -> Vec<i32> {
    let mut permutation: Vec<i32> = (0..size as i32).collect();
    for (step, &pivot) in pivots.iter().enumerate() {
        permutation.swap(step, pivot as usize);
    }
    permutation
}

/// Factor a row-major matrix in place with partial pivoting and store the interchanges.
///
/// A column in which all candidate pivots are zero is skipped, like in LAPACK.
fn factor_without_division_by_zero<T: Real>(
    matrix: &mut [T],
    rows: usize,
    columns: usize,
    pivots: &mut [i32],
) {
    for step in 0..rows.min(columns) {
        let mut found = step;
        for row in step + 1..rows {
            if matrix[row * columns + step].abs() > matrix[found * columns + step].abs() {
                found = row;
            }
        }
        pivots[step] = found as i32;
        for column in 0..columns {
            matrix.swap(step * columns + column, found * columns + column);
        }
        let pivot = matrix[step * columns + step];
        if pivot == T::zero() {
            continue;
        }
        for row in step + 1..rows {
            let factor = matrix[row * columns + step] / pivot;
            matrix[row * columns + step] = factor;
            for column in step + 1..columns {
                let update = factor * matrix[step * columns + column];
                matrix[row * columns + column] -= update;
            }
        }
    }
}

/// Factor each matrix of an array and return the packed factors, the pivots and the permutation.
fn factor_stack<T: Real>(
    array: &ndarray::CowArray<T, IxDyn>,
) -> PyResult<(ArrayD<T>, ArrayD<i32>, ArrayD<i32>)> {
    let stack = MatrixStack::from_array("lu", array)?;
    let (rows, columns) = (stack.rows, stack.columns);
    let pivot_count = rows.min(columns);
    use_sequential_decompositions();
    let mut packed = stack.clone();
    let mut pivots = Vec::with_capacity(stack.matrix_count() * pivot_count);
    let mut permutations = Vec::with_capacity(stack.matrix_count() * rows);
    for index in 0..stack.matrix_count() {
        let mut matrix_pivots = vec![0i32; pivot_count];
        if pivot_count > 0 {
            let source = &stack.values[index * rows * columns..(index + 1) * rows * columns];
            let destination =
                &mut packed.values[index * rows * columns..(index + 1) * rows * columns];
            let factorization = stack.matrix(index).partial_piv_lu();
            let (lower, upper) = (factorization.L(), factorization.U());
            for row in 0..rows {
                for column in 0..columns {
                    destination[row * columns + column] = if column < row {
                        lower[(row, column)]
                    } else {
                        upper[(row, column)]
                    };
                }
            }
            if source.iter().all(|value| value.is_finite())
                && destination.iter().any(|value| !value.is_finite())
            {
                // The `faer` factorization divides by a zero pivot. This function skips the
                // division, so a singular matrix has finite factors.
                destination.copy_from_slice(source);
                factor_without_division_by_zero(destination, rows, columns, &mut matrix_pivots);
            } else {
                // The final row order is converted to the sequence of interchanges that creates it.
                let (forward, _) = factorization.P().arrays();
                let mut current: Vec<usize> = (0..rows).collect();
                let mut position: Vec<usize> = (0..rows).collect();
                for (step, pivot) in matrix_pivots.iter_mut().enumerate() {
                    let found = position[forward[step]];
                    *pivot = found as i32;
                    current.swap(step, found);
                    position[current[step]] = step;
                    position[current[found]] = found;
                }
            }
        }
        permutations.extend(convert_pivots_to_permutation(&matrix_pivots, rows));
        pivots.extend(matrix_pivots);
    }
    let mut pivot_shape = stack.batch_shape.clone();
    pivot_shape.push(pivot_count);
    let mut permutation_shape = stack.batch_shape.clone();
    permutation_shape.push(rows);
    let pivots = ArrayD::from_shape_vec(IxDyn(&pivot_shape), pivots)
        .expect("The pivots have one element for each index of their shape.");
    let permutations = ArrayD::from_shape_vec(IxDyn(&permutation_shape), permutations)
        .expect("The permutations have one element for each index of their shape.");
    Ok((packed.into_array(), pivots, permutations))
}

/// The `lu_pivots_to_permutation` primitive, which converts row interchanges to a permutation.
///
/// The operand has the dtype `int32` and contains the interchanges of the `lu` primitive in its
/// last dimension. The result has `permutation_size` elements in its last dimension. An
/// interchange that is not a row index of the permutation raises a `ValueError`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LuPivotsToPermutation {
    /// The number of rows of the permutation.
    pub permutation_size: usize,
}

impl LuPivotsToPermutation {
    /// Read the `permutation_size` parameter.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        Ok(LuPivotsToPermutation {
            permutation_size: parse_parameter(parameters, "permutation_size")?,
        })
    }

    /// Convert the interchanges in the last dimension of the operand to permutations.
    pub fn evaluate<'r>(&self, operand: &DynValue) -> PyResult<DynValue<'r>> {
        let DynValue::I32(array) = operand else {
            return Err(create_unsupported_dtype_error(
                "lu_pivots_to_permutation",
                operand,
            ));
        };
        let shape = array.shape();
        let Some((&pivot_count, batch_shape)) = shape.split_last() else {
            return Err(create_invalid_parameter_error(
                "lu_pivots_to_permutation",
                "The operand must have at least 1 dimension.".to_string(),
            ));
        };
        if pivot_count > self.permutation_size {
            return Err(create_invalid_parameter_error(
                "lu_pivots_to_permutation",
                format!(
                    "The operand has {pivot_count} interchanges, which is more than the \
                     permutation size {}.",
                    self.permutation_size
                ),
            ));
        }
        let pivots = super::copy_to_standard_layout(array.view())
            .into_raw_vec_and_offset()
            .0;
        if pivots
            .iter()
            .any(|&pivot| pivot < 0 || pivot as usize >= self.permutation_size)
        {
            return Err(create_invalid_parameter_error(
                "lu_pivots_to_permutation",
                format!(
                    "Each interchange must be in the range 0 to {}.",
                    self.permutation_size
                ),
            ));
        }
        let batch_count: usize = batch_shape.iter().product();
        let mut permutations = Vec::with_capacity(batch_count * self.permutation_size);
        for index in 0..batch_count {
            permutations.extend(convert_pivots_to_permutation(
                &pivots[index * pivot_count..(index + 1) * pivot_count],
                self.permutation_size,
            ));
        }
        let mut result_shape = batch_shape.to_vec();
        result_shape.push(self.permutation_size);
        let result = ArrayD::from_shape_vec(IxDyn(&result_shape), permutations)
            .expect("The permutations have one element for each index of their shape.");
        Ok(DynValue::I32(result.into()))
    }
}

#[cfg(test)]
mod tests {
    //! Tests for the `lu` and `lu_pivots_to_permutation` primitives.

    use super::{Lu, LuPivotsToPermutation};
    use crate::dtype::{DynValue, assert_value_eq};
    use ndarray::array;
    use pyo3::PyResult;
    use pyo3::exceptions::{PyTypeError, PyValueError};
    use pyo3::prelude::Python;

    /// Check that a result is an error of the given exception type.
    fn assert_error<T: std::fmt::Debug, E: pyo3::type_object::PyTypeInfo>(result: PyResult<T>) {
        Python::attach(|py| assert!(result.unwrap_err().is_instance_of::<E>(py)));
    }

    /// The `lu` primitive supports `float32`, singular matrices and rejects other dtypes.
    #[test]
    fn lu_supports_float32_and_singular_matrices() {
        let singular = DynValue::F32(array![[0.0f32, 0.0], [0.0, 0.0]].into_dyn().into());
        let results = Lu.evaluate(&singular).unwrap();
        assert_value_eq!(
            results[0],
            F32,
            array![[0.0f32, 0.0], [0.0, 0.0]].into_dyn()
        );
        let integers = DynValue::I32(array![[1i32]].into_dyn().into());
        assert_error::<_, PyTypeError>(Lu.evaluate(&integers));
    }

    /// The `lu_pivots_to_permutation` primitive rejects operands that are not valid.
    #[test]
    fn pivots_to_permutation_checks_operand() {
        let conversion = LuPivotsToPermutation {
            permutation_size: 3,
        };
        let pivots = DynValue::I32(array![2i32, 2].into_dyn().into());
        let permutation = conversion.evaluate(&pivots).unwrap();
        assert_value_eq!(permutation, I32, array![2i32, 0, 1].into_dyn());
        let scalar = DynValue::I32(ndarray::arr0(0i32).into_dyn().into());
        assert_error::<_, PyValueError>(conversion.evaluate(&scalar));
        let too_many = DynValue::I32(array![0i32, 1, 2, 2].into_dyn().into());
        assert_error::<_, PyValueError>(conversion.evaluate(&too_many));
        let out_of_range = DynValue::I32(array![0i32, 3].into_dyn().into());
        assert_error::<_, PyValueError>(conversion.evaluate(&out_of_range));
        let negative = DynValue::I32(array![-1i32].into_dyn().into());
        assert_error::<_, PyValueError>(conversion.evaluate(&negative));
        let floats = DynValue::F32(array![0.0f32].into_dyn().into());
        assert_error::<_, PyTypeError>(conversion.evaluate(&floats));
    }
}
