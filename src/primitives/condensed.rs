//! The primitives `hessenberg`, `tridiagonal` and `tridiagonal_solve`.
//!
//! The first two reduce a matrix to a condensed form with Householder reflections and store the
//! reflections in the LAPACK layout, so that the results are interchangeable with the results of
//! JAX. The third solves systems with a tridiagonal matrix. This module also contains the
//! Hessenberg reduction that the primitive `schur` uses. All computations run in double
//! precision, and the results are rounded to the dtype of the operand.

use ndarray::{ArrayD, CowArray, IxDyn};
use num_traits::NumCast;
use pyo3::{PyResult, prelude::*, types::PyDict};

use super::invalid_parameter;
use super::matrix::{MatrixStack, Real, dispatch_real};
use crate::dtype::{DynValue, unsupported_dtypes_error};
use crate::parse::parse_parameter;

/// Convert the elements of a block to double precision.
pub(super) fn widen_block<T: Real>(block: &[T]) -> Vec<f64> {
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
pub(super) fn narrow_into_block<T: Real>(values: &[f64], block: &mut [T]) {
    for (destination, value) in block.iter_mut().zip(values) {
        *destination = <T as NumCast>::from(*value).expect("A `float64` value converts.");
    }
}

/// Return the number of rows of the square matrices in a stack, or an error for other matrices.
pub(super) fn require_square<T>(primitive: &str, stack: &MatrixStack<T>) -> PyResult<usize> {
    if stack.rows == stack.columns {
        Ok(stack.rows)
    } else {
        Err(invalid_parameter(
            primitive,
            format!(
                "The matrices must be square, but they have {} rows and {} columns.",
                stack.rows, stack.columns
            ),
        ))
    }
}

/// Create the shape of an array with one vector for each matrix of a stack.
pub(super) fn vector_shape(batch_shape: &[usize], length: usize) -> Vec<usize> {
    let mut shape = batch_shape.to_vec();
    shape.push(length);
    shape
}

/// Create an array of the given shape from its elements in row-major order.
pub(super) fn array_from_values<T>(shape: &[usize], values: Vec<T>) -> ArrayD<T> {
    ArrayD::from_shape_vec(IxDyn(shape), values)
        .expect("The values have one element for each index of their shape.")
}

/// Compute the elementary reflector `H = I - tau v v^T` that maps `(alpha, tail)` to
/// `(beta, 0)`, where `v` has the first element 1 and the elements of `tail` after the first.
///
/// The function replaces `tail` with the elements of `v` after the first and returns
/// `(beta, tau)`. If `tail` is zero, then `H` is the identity matrix and `tau` is zero.
fn generate_reflector(alpha: f64, tail: &mut [f64]) -> (f64, f64) {
    let tail_norm = tail.iter().map(|value| value * value).sum::<f64>().sqrt();
    if tail_norm == 0.0 {
        return (alpha, 0.0);
    }
    let beta = -alpha.hypot(tail_norm).copysign(alpha);
    let scale = 1.0 / (alpha - beta);
    for value in tail.iter_mut() {
        *value *= scale;
    }
    (beta, (beta - alpha) / beta)
}

/// Reduce a square matrix to upper Hessenberg form by orthogonal similarity.
///
/// The matrix is in row-major order. On return, the upper Hessenberg matrix is in the upper
/// triangle and the first subdiagonal. The elements below the first subdiagonal contain the
/// reflection vectors, and the returned vector contains the factors `tau` of the reflections.
pub(super) fn reduce_to_hessenberg(matrix: &mut [f64], size: usize) -> Vec<f64> {
    let mut factors = vec![0.0; size.saturating_sub(1)];
    for column in 0..size.saturating_sub(1) {
        let mut tail: Vec<f64> = (column + 2..size)
            .map(|row| matrix[row * size + column])
            .collect();
        let (beta, factor) = generate_reflector(matrix[(column + 1) * size + column], &mut tail);
        factors[column] = factor;
        if factor != 0.0 {
            // The reflection vector has the element 1 followed by the tail.
            let mut vector = vec![1.0];
            vector.extend_from_slice(&tail);
            // The reflection from the right changes the columns after the current column.
            for row in 0..size {
                let projection: f64 = vector
                    .iter()
                    .enumerate()
                    .map(|(offset, value)| matrix[row * size + column + 1 + offset] * value)
                    .sum();
                for (offset, value) in vector.iter().enumerate() {
                    matrix[row * size + column + 1 + offset] -= factor * projection * value;
                }
            }
            // The reflection from the left changes the rows after the current column.
            for target in column + 1..size {
                let projection: f64 = vector
                    .iter()
                    .enumerate()
                    .map(|(offset, value)| matrix[(column + 1 + offset) * size + target] * value)
                    .sum();
                for (offset, value) in vector.iter().enumerate() {
                    matrix[(column + 1 + offset) * size + target] -= factor * projection * value;
                }
            }
        }
        matrix[(column + 1) * size + column] = beta;
        for (offset, value) in tail.iter().enumerate() {
            matrix[(column + 2 + offset) * size + column] = *value;
        }
    }
    factors
}

/// Create the orthogonal matrix `Q` of the Hessenberg reduction from the output of
/// `reduce_to_hessenberg`.
pub(super) fn form_hessenberg_basis(reduced: &[f64], factors: &[f64], size: usize) -> Vec<f64> {
    let mut basis = vec![0.0; size * size];
    for diagonal in 0..size {
        basis[diagonal * size + diagonal] = 1.0;
    }
    // The reflections are applied from the last to the first to the identity matrix.
    for (column, factor) in factors.iter().enumerate().rev() {
        let mut vector = vec![1.0];
        vector.extend((column + 2..size).map(|row| reduced[row * size + column]));
        for target in column + 1..size {
            let projection: f64 = vector
                .iter()
                .enumerate()
                .map(|(offset, value)| basis[(column + 1 + offset) * size + target] * value)
                .sum();
            for (offset, value) in vector.iter().enumerate() {
                basis[(column + 1 + offset) * size + target] -= factor * projection * value;
            }
        }
    }
    basis
}

/// The `hessenberg` primitive, which reduces each square matrix to upper Hessenberg form.
///
/// The outputs are the matrix in the LAPACK layout and the factors of the reflections. The upper
/// triangle and the first subdiagonal of the first output contain the Hessenberg matrix. The
/// elements below the first subdiagonal contain the vectors of the reflections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hessenberg;

impl Hessenberg {
    /// Reduce each matrix in the last two dimensions of the operand.
    pub fn evaluate<'r>(&self, operand: &DynValue) -> PyResult<Vec<DynValue<'r>>> {
        dispatch_real!("hessenberg", operand, |array| Self::reduce_stack(array))
    }

    /// Reduce each matrix of an array and return the reduced matrices and the reflection factors.
    fn reduce_stack<T: Real>(array: &CowArray<T, IxDyn>) -> PyResult<Vec<ArrayD<T>>> {
        let mut stack = MatrixStack::from_array("hessenberg", array)?;
        let size = require_square("hessenberg", &stack)?;
        let factor_count = size.saturating_sub(1);
        let mut factors = vec![T::zero(); stack.matrix_count() * factor_count];
        for index in 0..stack.matrix_count() {
            let block = &mut stack.values[index * size * size..(index + 1) * size * size];
            let mut matrix = widen_block(block);
            let reflection_factors = reduce_to_hessenberg(&mut matrix, size);
            narrow_into_block(&matrix, block);
            narrow_into_block(
                &reflection_factors,
                &mut factors[index * factor_count..(index + 1) * factor_count],
            );
        }
        let factor_shape = vector_shape(&stack.batch_shape, factor_count);
        Ok(vec![
            stack.into_array(),
            array_from_values(&factor_shape, factors),
        ])
    }
}

/// The `tridiagonal` primitive, which reduces each symmetric matrix to tridiagonal form.
///
/// The primitive reads only the lower triangle of each matrix if `lower` is true, and only the
/// upper triangle otherwise. The outputs are the matrix in the LAPACK layout, the diagonal, the
/// off-diagonal and the factors of the reflections. The triangle that the primitive reads
/// contains the vectors of the reflections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tridiagonal {
    /// If true, the lower triangle of each matrix is read.
    pub lower: bool,
}

/// The results of the reduction of one matrix to tridiagonal form.
struct TridiagonalOutputs {
    /// The reduced matrix in row-major order.
    matrix: Vec<f64>,
    /// The diagonal of the tridiagonal matrix.
    diagonal: Vec<f64>,
    /// The off-diagonal of the tridiagonal matrix.
    off_diagonal: Vec<f64>,
    /// The factors of the reflections.
    factors: Vec<f64>,
}

impl Tridiagonal {
    /// Read the `lower` parameter.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        Ok(Tridiagonal {
            lower: parse_parameter(parameters, "lower")?,
        })
    }

    /// Reduce each matrix in the last two dimensions of the operand.
    pub fn evaluate<'r>(&self, operand: &DynValue) -> PyResult<Vec<DynValue<'r>>> {
        dispatch_real!("tridiagonal", operand, |array| self.reduce_stack(array))
    }

    /// Reduce each matrix of an array and return the four outputs of the primitive.
    fn reduce_stack<T: Real>(&self, array: &CowArray<T, IxDyn>) -> PyResult<Vec<ArrayD<T>>> {
        let mut stack = MatrixStack::from_array("tridiagonal", array)?;
        let size = require_square("tridiagonal", &stack)?;
        let count = stack.matrix_count();
        let off_diagonal_length = size.saturating_sub(1);
        let mut diagonal = vec![T::zero(); count * size];
        let mut off_diagonal = vec![T::zero(); count * off_diagonal_length];
        let mut factors = vec![T::zero(); count * off_diagonal_length];
        for index in 0..count {
            let block = &mut stack.values[index * size * size..(index + 1) * size * size];
            let outputs = self.reduce_matrix(widen_block(block), size);
            narrow_into_block(&outputs.matrix, block);
            narrow_into_block(
                &outputs.diagonal,
                &mut diagonal[index * size..(index + 1) * size],
            );
            let range = index * off_diagonal_length..(index + 1) * off_diagonal_length;
            narrow_into_block(&outputs.off_diagonal, &mut off_diagonal[range.clone()]);
            narrow_into_block(&outputs.factors, &mut factors[range]);
        }
        let diagonal_shape = vector_shape(&stack.batch_shape, size);
        let off_diagonal_shape = vector_shape(&stack.batch_shape, off_diagonal_length);
        Ok(vec![
            stack.into_array(),
            array_from_values(&diagonal_shape, diagonal),
            array_from_values(&off_diagonal_shape, off_diagonal),
            array_from_values(&off_diagonal_shape, factors),
        ])
    }

    /// Reduce one matrix with the algorithm of the LAPACK function `dsytd2`.
    fn reduce_matrix(&self, mut matrix: Vec<f64>, size: usize) -> TridiagonalOutputs {
        let mut diagonal = vec![0.0; size];
        let mut off_diagonal = vec![0.0; size.saturating_sub(1)];
        let mut factors = vec![0.0; size.saturating_sub(1)];
        for step in 0..size.saturating_sub(1) {
            // The reflection acts on a window of the matrix. The lower triangle reduces the
            // columns from the first to the last. The upper triangle reduces the columns from the
            // last to the first.
            let (window_start, pivot, tail_positions) = if self.lower {
                let tail: Vec<usize> = (step + 2..size).map(|row| row * size + step).collect();
                (step + 1, (step + 1) * size + step, tail)
            } else {
                let last = size - 2 - step;
                let tail: Vec<usize> = (0..last).map(|row| row * size + last + 1).collect();
                (0, last * size + last + 1, tail)
            };
            let mut tail: Vec<f64> = tail_positions.iter().map(|&at| matrix[at]).collect();
            let (beta, factor) = generate_reflector(matrix[pivot], &mut tail);
            if factor != 0.0 {
                // The element 1 of the reflection vector is the first element for the lower
                // triangle and the last element for the upper triangle.
                let mut vector = tail.clone();
                if self.lower {
                    vector.insert(0, 1.0);
                } else {
                    vector.push(1.0);
                }
                self.apply_symmetric_reflection(&mut matrix, size, window_start, &vector, factor);
            }
            matrix[pivot] = beta;
            for (&at, value) in tail_positions.iter().zip(&tail) {
                matrix[at] = *value;
            }
            off_diagonal[step] = beta;
            factors[step] = factor;
            // The diagonal element is final after the reflection of the previous window.
            let diagonal_index = if self.lower { step } else { size - 1 - step };
            diagonal[diagonal_index] = matrix[diagonal_index * size + diagonal_index];
        }
        if size > 0 {
            let last_index = if self.lower { size - 1 } else { 0 };
            diagonal[last_index] = matrix[last_index * size + last_index];
        }
        // The upper triangle stores the off-diagonal and the factors in reverse order.
        if !self.lower {
            off_diagonal.reverse();
            factors.reverse();
        }
        TridiagonalOutputs {
            matrix,
            diagonal,
            off_diagonal,
            factors,
        }
    }

    /// Apply the reflection with the vector `vector` and the factor `factor` from both sides to
    /// the symmetric window of the matrix that starts at `window_start`.
    ///
    /// The method reads and writes only the triangle that the primitive uses.
    fn apply_symmetric_reflection(
        &self,
        matrix: &mut [f64],
        size: usize,
        window_start: usize,
        vector: &[f64],
        factor: f64,
    ) {
        let length = vector.len();
        let index = |row: usize, column: usize| (window_start + row) * size + window_start + column;
        // Return whether the element is in the triangle that the primitive reads.
        let in_triangle = |row: usize, column: usize| {
            if self.lower {
                row >= column
            } else {
                row <= column
            }
        };
        // Return the position of the element in the triangle that the primitive reads.
        let stored = |row: usize, column: usize| {
            if in_triangle(row, column) {
                index(row, column)
            } else {
                index(column, row)
            }
        };
        let mut product: Vec<f64> = (0..length)
            .map(|row| {
                (0..length)
                    .map(|column| matrix[stored(row, column)] * vector[column])
                    .sum::<f64>()
                    * factor
            })
            .collect();
        let correction = -0.5
            * factor
            * product
                .iter()
                .zip(vector)
                .map(|(left, right)| left * right)
                .sum::<f64>();
        for (value, element) in product.iter_mut().zip(vector) {
            *value += correction * element;
        }
        for column in 0..length {
            for row in 0..length {
                if in_triangle(row, column) {
                    matrix[index(row, column)] -=
                        vector[row] * product[column] + product[row] * vector[column];
                }
            }
        }
    }
}

/// The `tridiagonal_solve` primitive, which solves `A X = B` for tridiagonal matrices `A`.
///
/// The operands are the lower diagonal, the diagonal, the upper diagonal and the right-hand
/// sides. The first element of the lower diagonal and the last element of the upper diagonal are
/// not read. The solver uses partial pivoting. A singular matrix gives non-finite results.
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
            _ => Err(unsupported_dtypes_error(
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
            return Err(invalid_parameter(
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
    //! Tests for the `hessenberg`, `tridiagonal` and `tridiagonal_solve` primitives.

    use super::*;
    use ndarray::array;
    use pyo3::exceptions::{PyTypeError, PyValueError};

    /// Check that a result is an error of the given exception type.
    fn assert_error<T: std::fmt::Debug, E: pyo3::type_object::PyTypeInfo>(result: PyResult<T>) {
        Python::initialize();
        Python::attach(|py| assert!(result.unwrap_err().is_instance_of::<E>(py)));
    }

    /// Return the elements of the output of a primitive with the dtype `float64`.
    fn unwrap_output(value: &DynValue) -> Vec<f64> {
        // The statement stays on one line so that the unreachable branch is not a separate line.
        #[rustfmt::skip]
        let DynValue::F64(array) = value else { unreachable!() };
        array.iter().copied().collect()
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

    /// `require_square` returns the size of a square matrix and rejects other matrices.
    #[test]
    fn require_square_rejects_a_rectangular_matrix() {
        let square = MatrixStack {
            batch_shape: vec![],
            rows: 3,
            columns: 3,
            values: vec![0.0f64; 9],
        };
        assert_eq!(require_square("hessenberg", &square).unwrap(), 3);
        let wide = MatrixStack {
            batch_shape: vec![],
            rows: 2,
            columns: 3,
            values: vec![0.0f64; 6],
        };
        assert_error::<_, PyValueError>(require_square("hessenberg", &wide));
    }

    /// `vector_shape` appends the length to the batch shape, and `array_from_values` creates an
    /// array from row-major elements.
    #[test]
    fn shapes_and_arrays_are_created_from_batch_shapes() {
        assert_eq!(vector_shape(&[2, 3], 4), vec![2, 3, 4]);
        assert_eq!(vector_shape(&[], 4), vec![4]);
        let created = array_from_values(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(created, array![[1.0, 2.0], [3.0, 4.0]].into_dyn());
    }

    /// `reduce_to_hessenberg` and `form_hessenberg_basis` create a basis `Q` with `Q H Q^T`
    /// equal to the matrix, and `H` has zeros below the first subdiagonal.
    #[test]
    fn hessenberg_reduction_reproduces_the_matrix() {
        let size = 4;
        let original: Vec<f64> = (0..size * size)
            .map(|index| ((index * 7 + 3) % 11) as f64)
            .collect();
        let mut reduced = original.clone();
        let factors = reduce_to_hessenberg(&mut reduced, size);
        let basis = form_hessenberg_basis(&reduced, &factors, size);
        let mut hessenberg = reduced.clone();
        for row in 0..size {
            for column in 0..size {
                if row > column + 1 {
                    hessenberg[row * size + column] = 0.0;
                }
            }
        }
        for row in 0..size {
            for column in 0..size {
                let mut value = 0.0;
                for inner in 0..size {
                    for other in 0..size {
                        value += basis[row * size + inner]
                            * hessenberg[inner * size + other]
                            * basis[column * size + other];
                    }
                }
                assert!((value - original[row * size + column]).abs() < 1e-10);
            }
        }
    }

    /// The reductions reject operands that are not square matrices of a floating-point dtype.
    #[test]
    fn reductions_check_operands() {
        let wide = float64(array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]].into_dyn());
        assert_error::<_, PyValueError>(Hessenberg.evaluate(&wide));
        assert_error::<_, PyValueError>(Tridiagonal { lower: true }.evaluate(&wide));
        let integers = DynValue::I32(array![[1i32]].into_dyn().into());
        assert_error::<_, PyTypeError>(Hessenberg.evaluate(&integers));
        assert_error::<_, PyTypeError>(Tridiagonal { lower: false }.evaluate(&integers));
    }

    /// A matrix that is reduced already has reflections with the factor zero.
    #[test]
    fn reductions_keep_reduced_matrices() {
        let reduced = array![[1.0, 2.0, 0.0], [3.0, 4.0, 5.0], [0.0, 6.0, 7.0]];
        let outputs = Hessenberg
            .evaluate(&float64(reduced.clone().into_dyn()))
            .unwrap();
        assert!(
            unwrap_output(&outputs[1])
                .iter()
                .all(|factor| *factor == 0.0)
        );
        let outputs = Tridiagonal { lower: true }
            .evaluate(&float64(reduced.into_dyn()))
            .unwrap();
        assert_eq!(outputs.len(), 4);
    }

    /// The reductions accept matrices without rows.
    #[test]
    fn reductions_accept_empty_matrices() {
        let empty = float64(ArrayD::zeros(IxDyn(&[0, 0])));
        for lower in [true, false] {
            let outputs = Tridiagonal { lower }.evaluate(&empty).unwrap();
            assert_eq!(outputs[1].shape(), &[0]);
        }
        assert_eq!(Hessenberg.evaluate(&empty).unwrap()[1].shape(), &[0]);
    }

    /// The `tridiagonal` primitive reads the parameter `lower`.
    #[test]
    fn tridiagonal_parses_lower() {
        Python::initialize();
        Python::attach(|py| {
            let parameters = PyDict::new(py);
            parameters.set_item("lower", true).unwrap();
            assert!(Tridiagonal::parse(&parameters).unwrap().lower);
        });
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
