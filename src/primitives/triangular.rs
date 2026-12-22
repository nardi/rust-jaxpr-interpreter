//! The primitives `cholesky` and `triangular_solve`, which use triangular matrices.

use faer::{
    MatMut, MatRef, Par, Side,
    linalg::triangular_solve::{
        solve_lower_triangular_in_place, solve_unit_lower_triangular_in_place,
        solve_unit_upper_triangular_in_place, solve_upper_triangular_in_place,
    },
};
use ndarray::{ArrayD, CowArray, IxDyn};
use pyo3::{PyResult, prelude::*, types::PyDict};

use super::create_invalid_parameter_error;
use super::matrix::{
    MatrixStack, Real, dispatch_real, use_sequential_decompositions, write_row_major,
};
use crate::dtype::DynValue;
use crate::parse::parse_parameter;

/// The `cholesky` primitive, which factors a symmetric positive definite matrix as `L L^T`.
///
/// The primitive reads only the lower triangle of each matrix. The result has the factor `L` in
/// the lower triangle, and the upper triangle contains the elements of the operand. If a matrix is
/// not positive definite, all elements of its result are NaN.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cholesky;

impl Cholesky {
    /// Compute the factor of each matrix in the last two dimensions of the operand.
    pub fn evaluate<'r>(&self, operand: &DynValue) -> PyResult<DynValue<'r>> {
        let results = dispatch_real!("cholesky", operand, |array| factor_stack(array))?;
        Ok(results
            .into_iter()
            .next()
            .expect("The factorization returns one array."))
    }
}

/// Factor each matrix of an array with the Cholesky decomposition.
fn factor_stack<T: Real>(array: &CowArray<T, IxDyn>) -> PyResult<Vec<ArrayD<T>>> {
    let mut stack = MatrixStack::from_array("cholesky", array)?;
    if stack.rows != stack.columns {
        return Err(create_invalid_parameter_error(
            "cholesky",
            format!(
                "The matrices must be square, but they have {} rows and {} columns.",
                stack.rows, stack.columns
            ),
        ));
    }
    let size = stack.rows;
    use_sequential_decompositions();
    let mut results = stack.clone();
    if size > 0 {
        for index in 0..stack.matrix_count() {
            let destination = &mut results.values[index * size * size..(index + 1) * size * size];
            match stack.matrix(index).llt(Side::Lower) {
                Ok(factorization) => {
                    // The upper triangle keeps the elements of the operand.
                    for row in 0..size {
                        for column in 0..=row {
                            destination[row * size + column] = factorization.L()[(row, column)];
                        }
                    }
                }
                Err(_) => destination.fill(T::nan()),
            }
        }
    }
    stack.values = results.values;
    Ok(vec![stack.into_array()])
}

/// The `triangular_solve` primitive, which solves a linear system with a triangular matrix.
///
/// The primitive solves `op(a) x = b` if `left_side` is true and `x op(a) = b` otherwise, where
/// `op(a)` is `a` or the transpose of `a`. Only the triangle of `a` that `lower` selects is read,
/// and the diagonal is read only if `unit_diagonal` is false. The `conjugate_a` parameter has no
/// effect, because the dtypes are real.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TriangularSolve {
    /// If true, the matrix is the left factor of the product.
    pub left_side: bool,
    /// If true, the lower triangle of the matrix is read, and the upper triangle otherwise.
    pub lower: bool,
    /// If true, the transpose of the matrix is used.
    pub transpose_a: bool,
    /// If true, the diagonal of the matrix is not read and is taken as 1.
    pub unit_diagonal: bool,
}

impl TriangularSolve {
    /// Read the `left_side`, `lower`, `transpose_a` and `unit_diagonal` parameters.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        Ok(TriangularSolve {
            left_side: parse_parameter(parameters, "left_side")?,
            lower: parse_parameter(parameters, "lower")?,
            transpose_a: parse_parameter(parameters, "transpose_a")?,
            unit_diagonal: parse_parameter(parameters, "unit_diagonal")?,
        })
    }

    /// Solve the systems for the matrices `matrix` and the right-hand sides `right_hand_side`.
    pub fn evaluate<'r>(
        &self,
        matrix: &DynValue,
        right_hand_side: &DynValue,
    ) -> PyResult<DynValue<'r>> {
        match (matrix, right_hand_side) {
            (DynValue::F32(matrix), DynValue::F32(right_hand_side)) => self
                .solve_stack(matrix, right_hand_side)
                .map(|array| DynValue::F32(array.into())),
            (DynValue::F64(matrix), DynValue::F64(right_hand_side)) => self
                .solve_stack(matrix, right_hand_side)
                .map(|array| DynValue::F64(array.into())),
            _ => Err(crate::dtype::create_unsupported_dtypes_error(
                "triangular_solve",
                matrix,
                right_hand_side,
            )),
        }
    }

    /// Solve one system for each matrix in the last two dimensions of the operands.
    fn solve_stack<T: Real>(
        &self,
        matrix: &CowArray<T, IxDyn>,
        right_hand_side: &CowArray<T, IxDyn>,
    ) -> PyResult<ArrayD<T>> {
        let matrices = MatrixStack::from_array("triangular_solve", matrix)?;
        let right_hand_sides = MatrixStack::from_array("triangular_solve", right_hand_side)?;
        let (size, other) = if self.left_side {
            (right_hand_sides.rows, right_hand_sides.columns)
        } else {
            (right_hand_sides.columns, right_hand_sides.rows)
        };
        if matrices.rows != matrices.columns
            || matrices.rows != size
            || matrices.batch_shape != right_hand_sides.batch_shape
        {
            return Err(create_invalid_parameter_error(
                "triangular_solve",
                format!(
                    "The shapes {:?} and {:?} do not describe a triangular system.",
                    matrix.shape(),
                    right_hand_side.shape()
                ),
            ));
        }
        let mut results = right_hand_sides.clone();
        if size > 0 && other > 0 {
            for index in 0..matrices.matrix_count() {
                let mut effective = matrices.matrix(index);
                let mut lower = self.lower;
                if self.transpose_a {
                    effective = effective.transpose();
                    lower = !lower;
                }
                // For a system `x t = b` the transposed system `t^T x^T = b^T` is solved.
                let mut solution = if self.left_side {
                    right_hand_sides.matrix(index).to_owned()
                } else {
                    effective = effective.transpose();
                    lower = !lower;
                    right_hand_sides.matrix(index).transpose().to_owned()
                };
                self.solve_in_place(effective, lower, solution.as_mut());
                let destination =
                    &mut results.values[index * size * other..(index + 1) * size * other];
                if self.left_side {
                    write_row_major(solution.as_ref(), destination);
                } else {
                    write_row_major(solution.transpose(), destination);
                }
            }
        }
        Ok(results.into_array())
    }

    /// Solve `triangle x = right_hand_side` and store `x` in `right_hand_side`.
    fn solve_in_place<T: Real>(
        &self,
        triangle: MatRef<'_, T>,
        lower: bool,
        right_hand_side: MatMut<'_, T>,
    ) {
        match (lower, self.unit_diagonal) {
            (true, false) => solve_lower_triangular_in_place(triangle, right_hand_side, Par::Seq),
            (true, true) => {
                solve_unit_lower_triangular_in_place(triangle, right_hand_side, Par::Seq)
            }
            (false, false) => solve_upper_triangular_in_place(triangle, right_hand_side, Par::Seq),
            (false, true) => {
                solve_unit_upper_triangular_in_place(triangle, right_hand_side, Par::Seq)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    //! Tests for the `cholesky` and `triangular_solve` primitives.

    use super::{Cholesky, TriangularSolve};
    use crate::dtype::{DynValue, assert_value_eq};
    use ndarray::{ArrayD, array};
    use pyo3::PyResult;
    use pyo3::exceptions::{PyTypeError, PyValueError};
    use pyo3::prelude::Python;

    /// Check that a result is an error of the given exception type.
    fn assert_error<T: std::fmt::Debug, E: pyo3::type_object::PyTypeInfo>(result: PyResult<T>) {
        Python::attach(|py| assert!(result.unwrap_err().is_instance_of::<E>(py)));
    }

    /// Create a `float32` value from nested rows.
    fn float32(rows: ArrayD<f32>) -> DynValue<'static> {
        DynValue::F32(rows.into())
    }

    /// The `cholesky` primitive supports `float32` and rejects other shapes and dtypes.
    #[test]
    fn cholesky_checks_operand() {
        let matrix = float32(array![[4.0f32, 2.0], [2.0, 3.0]].into_dyn());
        let result = Cholesky.evaluate(&matrix).unwrap();
        assert!(matches!(
            result,
            DynValue::F32(factor) if (factor[[0, 0]] - 2.0).abs() < 1e-6
        ));
        let rectangular = float32(array![[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0]].into_dyn());
        assert_error::<_, PyValueError>(Cholesky.evaluate(&rectangular));
        let vector = float32(array![1.0f32, 2.0].into_dyn());
        assert_error::<_, PyValueError>(Cholesky.evaluate(&vector));
        let integers = DynValue::I32(array![[1i32]].into_dyn().into());
        assert_error::<_, PyTypeError>(Cholesky.evaluate(&integers));
    }

    /// The `triangular_solve` primitive rejects shapes and dtypes that do not fit.
    #[test]
    fn triangular_solve_checks_operands() {
        let solve = TriangularSolve {
            left_side: true,
            lower: true,
            transpose_a: false,
            unit_diagonal: false,
        };
        let matrix = float32(array![[2.0f32, 0.0], [1.0, 4.0]].into_dyn());
        let right_hand_side = float32(array![[2.0f32], [6.0]].into_dyn());
        let solution = solve.evaluate(&matrix, &right_hand_side).unwrap();
        assert_value_eq!(solution, F32, array![[1.0f32], [1.25]].into_dyn());
        let wrong_rhs = float32(array![[1.0f32], [2.0], [3.0]].into_dyn());
        assert_error::<_, PyValueError>(solve.evaluate(&matrix, &wrong_rhs));
        let double = DynValue::F64(array![[1.0f64], [2.0]].into_dyn().into());
        assert_error::<_, PyTypeError>(solve.evaluate(&matrix, &double));
    }
}
