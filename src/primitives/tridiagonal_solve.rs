//! The primitive `tridiagonal_solve`, which solves systems with a tridiagonal matrix.
//!
//! The computation runs in double precision, and the results are rounded to the dtype of the
//! operand. The primitives `hessenberg`, `tridiagonal`, `schur` and `eig` have no native
//! implementation, because XLA computes them faster for matrices with 64 or more rows.

use ndarray::{ArrayD, CowArray, IxDyn};
use num_traits::NumCast;
use pyo3::PyResult;

use super::create_invalid_parameter_error;
use super::matrix::{MatrixStack, Real};
use crate::dtype::{DynValue, create_unsupported_dtypes_error};

/// Convert the elements of a block to double precision.
pub(crate) fn widen_block<T: Real>(block: &[T]) -> Vec<f64> {
    block
        .iter()
        .map(|value| {
            value
                .to_f64()
                .expect("A `float32` or `float64` value converts.")
        })
        .collect()
}

/// Convert double precision values to the element type of a block and store them in the block.
pub(crate) fn narrow_into_block<T: Real>(values: &[f64], block: &mut [T]) {
    for (destination, value) in block.iter_mut().zip(values) {
        *destination = <T as NumCast>::from(*value).expect("A `float64` value converts.");
    }
}

/// The `tridiagonal_solve` primitive, which solves `A X = B` for tridiagonal matrices `A`.
///
/// The operands are the lower diagonal, the diagonal, the upper diagonal and the right-hand sides.
/// The first element of the lower diagonal and the last element of the upper diagonal are not read.
/// The solver uses partial pivoting. The results for a singular matrix are not finite.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TridiagonalSolve;

impl TridiagonalSolve {
    /// Solve the systems with the given diagonals and right-hand sides.
    pub fn evaluate<'r>(
        &self,
        lower: &DynValue,
        diagonal: &DynValue,
        upper: &DynValue,
        right_hand_side: &DynValue,
    ) -> PyResult<Vec<DynValue<'r>>> {
        match (lower, diagonal, upper, right_hand_side) {
            (
                DynValue::F32(lower),
                DynValue::F32(diagonal),
                DynValue::F32(upper),
                DynValue::F32(right_hand_side),
            ) => Self::solve_stack(lower, diagonal, upper, right_hand_side)
                .map(|array| vec![DynValue::F32(array.into())]),
            (
                DynValue::F64(lower),
                DynValue::F64(diagonal),
                DynValue::F64(upper),
                DynValue::F64(right_hand_side),
            ) => Self::solve_stack(lower, diagonal, upper, right_hand_side)
                .map(|array| vec![DynValue::F64(array.into())]),
            _ => Err(create_unsupported_dtypes_error(
                "tridiagonal_solve",
                lower,
                right_hand_side,
            )),
        }
    }

    /// Solve the systems of the arrays, which have equal batch dimensions.
    fn solve_stack<T: Real>(
        lower: &CowArray<T, IxDyn>,
        diagonal: &CowArray<T, IxDyn>,
        upper: &CowArray<T, IxDyn>,
        right_hand_side: &CowArray<T, IxDyn>,
    ) -> PyResult<ArrayD<T>> {
        let stack = MatrixStack::from_array("tridiagonal_solve", right_hand_side)?;
        let (size, columns) = (stack.rows, stack.columns);
        let mut diagonal_shape = stack.batch_shape.clone();
        diagonal_shape.push(size);
        if [lower.shape(), diagonal.shape(), upper.shape()]
            .iter()
            .any(|shape| *shape != diagonal_shape.as_slice())
        {
            return Err(create_invalid_parameter_error(
                "tridiagonal_solve",
                format!(
                    "The diagonals must have the shape {diagonal_shape:?}, but they have the \
                     shapes {:?}, {:?} and {:?}.",
                    lower.shape(),
                    diagonal.shape(),
                    upper.shape()
                ),
            ));
        }
        let read = |array: &CowArray<T, IxDyn>| {
            widen_block(
                &super::copy_to_standard_layout(array.view())
                    .into_raw_vec_and_offset()
                    .0,
            )
        };
        let (lower_values, diagonal_values, upper_values) =
            (read(lower), read(diagonal), read(upper));
        let mut result = stack;
        for index in 0..result.matrix_count() {
            let range = index * size..(index + 1) * size;
            let block = &mut result.values[index * size * columns..(index + 1) * size * columns];
            let mut solution = widen_block(block);
            solve_tridiagonal_system(
                &lower_values[range.clone()],
                &diagonal_values[range.clone()],
                &upper_values[range],
                &mut solution,
                columns,
            );
            narrow_into_block(&solution, block);
        }
        Ok(result.into_array())
    }
}

/// Solve one tridiagonal system with Gaussian elimination and partial pivoting, as the LAPACK
/// function `dgtsv` does.
///
/// The right-hand sides are in row-major order with `columns` columns, and the solution replaces
/// them.
fn solve_tridiagonal_system(
    lower: &[f64],
    diagonal: &[f64],
    upper: &[f64],
    solution: &mut [f64],
    columns: usize,
) {
    let size = diagonal.len();
    if size == 0 {
        return;
    }
    let mut diagonal = diagonal.to_vec();
    let mut first_upper = upper.to_vec();
    // The second upper diagonal contains the fill-in that the row exchanges create.
    let mut second_upper = vec![0.0; size];
    for row in 0..size - 1 {
        let subdiagonal = lower[row + 1];
        if subdiagonal == 0.0 {
            continue;
        }
        if diagonal[row].abs() >= subdiagonal.abs() {
            let factor = subdiagonal / diagonal[row];
            diagonal[row + 1] -= factor * first_upper[row];
            for column in 0..columns {
                solution[(row + 1) * columns + column] -= factor * solution[row * columns + column];
            }
        } else {
            // The rows are exchanged, so that the larger element is the pivot.
            let factor = diagonal[row] / subdiagonal;
            diagonal[row] = subdiagonal;
            let displaced = diagonal[row + 1];
            diagonal[row + 1] = first_upper[row] - factor * displaced;
            if row + 2 < size {
                second_upper[row] = first_upper[row + 1];
                first_upper[row + 1] = -factor * second_upper[row];
            }
            first_upper[row] = displaced;
            for column in 0..columns {
                let upper_value = solution[row * columns + column];
                let lower_value = solution[(row + 1) * columns + column];
                solution[row * columns + column] = lower_value;
                solution[(row + 1) * columns + column] = upper_value - factor * lower_value;
            }
        }
    }
    // The back substitution solves the upper triangular system with three diagonals.
    for row in (0..size).rev() {
        for column in 0..columns {
            let mut value = solution[row * columns + column];
            if row + 1 < size {
                value -= first_upper[row] * solution[(row + 1) * columns + column];
            }
            if row + 2 < size {
                value -= second_upper[row] * solution[(row + 2) * columns + column];
            }
            solution[row * columns + column] = value / diagonal[row];
        }
    }
}

#[cfg(test)]
mod tests {
    //! Tests for the `tridiagonal_solve` primitive.

    use super::{TridiagonalSolve, narrow_into_block, widen_block};
    use crate::dtype::DynValue;
    use ndarray::array;
    use ndarray::{ArrayD, IxDyn};
    use pyo3::PyResult;
    use pyo3::exceptions::{PyTypeError, PyValueError};
    use pyo3::prelude::Python;

    /// Check that a result is an error of the given exception type.
    fn assert_error<T: std::fmt::Debug, E: pyo3::type_object::PyTypeInfo>(result: PyResult<T>) {
        Python::initialize();
        Python::attach(|py| assert!(result.unwrap_err().is_instance_of::<E>(py)));
    }

    /// Create a `float64` value from nested arrays.
    fn float64(array: ArrayD<f64>) -> DynValue<'static> {
        DynValue::F64(array.into())
    }

    /// `widen_block` and `narrow_into_block` convert between a block and double precision values.
    #[test]
    fn blocks_convert_to_double_precision_and_back() {
        let widened = widen_block(&[1.5f32, -2.0]);
        assert_eq!(widened, vec![1.5, -2.0]);
        let mut block = [0.0f32; 2];
        narrow_into_block(&widened, &mut block);
        assert_eq!(block, [1.5, -2.0]);
    }

    /// The `tridiagonal_solve` primitive checks the shapes and dtypes of its operands.
    #[test]
    fn tridiagonal_solve_checks_operands() {
        let diagonal = float64(array![1.0, 2.0].into_dyn());
        let short = float64(array![1.0].into_dyn());
        let right_hand_side = float64(array![[1.0], [2.0]].into_dyn());
        assert!(
            TridiagonalSolve
                .evaluate(&diagonal, &diagonal, &diagonal, &right_hand_side)
                .is_ok()
        );
        assert_error::<_, PyValueError>(TridiagonalSolve.evaluate(
            &short,
            &diagonal,
            &diagonal,
            &right_hand_side,
        ));
        let single = DynValue::F32(array![[1.0f32], [2.0]].into_dyn().into());
        assert_error::<_, PyTypeError>(
            TridiagonalSolve.evaluate(&diagonal, &diagonal, &diagonal, &single),
        );
    }

    /// A system without rows has an empty solution.
    #[test]
    fn tridiagonal_solve_accepts_empty_systems() {
        let empty = float64(ArrayD::zeros(IxDyn(&[0])));
        let right_hand_side = float64(ArrayD::zeros(IxDyn(&[0, 2])));
        let outputs = TridiagonalSolve
            .evaluate(&empty, &empty, &empty, &right_hand_side)
            .unwrap();
        assert_eq!(outputs[0].shape(), &[0, 2]);
    }
}
