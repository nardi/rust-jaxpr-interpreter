//! The primitives `qr` and `householder_product`, which create orthogonal matrices.

use ndarray::{ArrayD, CowArray, IxDyn};
use pyo3::{PyResult, exceptions::PyNotImplementedError, prelude::*, types::PyDict};

use super::create_invalid_parameter_error;
use super::matrix::{
    MatrixStack, Real, dispatch_real, use_sequential_decompositions, write_row_major,
};
use crate::dtype::{DynValue, create_unsupported_dtypes_error};
use crate::parse::parse_parameter;

/// The `qr` primitive, which factors each matrix as `A = Q R` with an orthogonal `Q`.
///
/// The factor `R` is upper triangular. If `full_matrices` is false, `Q` has `min(m, n)` columns and
/// `R` has `min(m, n)` rows. The signs of the columns of `Q` can differ from the results of other
/// libraries, and the product `Q R` is the same. The parameter `pivoting` must be false.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qr {
    /// If true, `Q` is square and `R` has the shape of the operand.
    pub full_matrices: bool,
}

impl Qr {
    /// Read the `full_matrices` and `pivoting` parameters.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        let pivoting: bool = parse_parameter(parameters, "pivoting")?;
        if pivoting {
            return Err(PyNotImplementedError::new_err(
                "The primitive `qr` does not support the parameter `pivoting` in oxijax.",
            ));
        }
        Ok(Qr {
            full_matrices: parse_parameter(parameters, "full_matrices")?,
        })
    }

    /// Factor each matrix in the last two dimensions of the operand.
    pub fn evaluate<'r>(&self, operand: &DynValue) -> PyResult<Vec<DynValue<'r>>> {
        dispatch_real!("qr", operand, |array| self.factor_stack(array))
    }

    /// Factor each matrix of an array and return the arrays `Q` and `R`.
    fn factor_stack<T: Real>(&self, array: &CowArray<T, IxDyn>) -> PyResult<Vec<ArrayD<T>>> {
        let stack = MatrixStack::from_array("qr", array)?;
        let (rows, columns) = (stack.rows, stack.columns);
        let size = rows.min(columns);
        use_sequential_decompositions();
        let (q_columns, r_rows) = if self.full_matrices {
            (rows, rows)
        } else {
            (size, size)
        };
        let mut q = MatrixStack::zeros(&stack.batch_shape, rows, q_columns);
        let mut r = MatrixStack::zeros(&stack.batch_shape, r_rows, columns);
        for index in 0..stack.matrix_count() {
            let q_block = &mut q.values[index * rows * q_columns..(index + 1) * rows * q_columns];
            let r_block = &mut r.values[index * r_rows * columns..(index + 1) * r_rows * columns];
            if size == 0 {
                // A matrix without elements has an identity as its square factor.
                for diagonal in 0..q_columns.min(rows) {
                    q_block[diagonal * q_columns + diagonal] = T::one();
                }
                continue;
            }
            let factorization = stack.matrix(index).qr();
            let q_matrix = if self.full_matrices {
                factorization.compute_Q()
            } else {
                factorization.compute_thin_Q()
            };
            write_row_major(q_matrix.as_ref(), q_block);
            let r_matrix = factorization.R();
            for row in 0..r_rows {
                for column in row..columns {
                    r_block[row * columns + column] = r_matrix[(row, column)];
                }
            }
        }
        Ok(vec![q.into_array(), r.into_array()])
    }
}

/// The `householder_product` primitive, which creates the first columns of an orthogonal matrix.
///
/// The first operand has the shape `(..., m, n)` and its columns below the diagonal contain the
/// reflection vectors. The second operand has the shape `(..., k)` and contains the scale factors.
/// The result is the product `H_0 ... H_{k-1}` of the reflections `H_i = I - tau_i v_i v_i^T`,
/// limited to its first `n` columns. The vector `v_i` has the entries 0 before position `i` and the
/// entry 1 at position `i`. After this position, it has the entries of column `i` of the operand.
/// The shapes must satisfy `m >= n >= k`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HouseholderProduct;

impl HouseholderProduct {
    /// Create the orthogonal matrices for the reflections and scale factors.
    pub fn evaluate<'r>(
        &self,
        reflections: &DynValue,
        factors: &DynValue,
    ) -> PyResult<DynValue<'r>> {
        match (reflections, factors) {
            (DynValue::F32(reflections), DynValue::F32(factors)) => {
                compute_product_stack(reflections, factors).map(|array| DynValue::F32(array.into()))
            }
            (DynValue::F64(reflections), DynValue::F64(factors)) => {
                compute_product_stack(reflections, factors).map(|array| DynValue::F64(array.into()))
            }
            _ => Err(create_unsupported_dtypes_error(
                "householder_product",
                reflections,
                factors,
            )),
        }
    }
}

/// Multiply the reflections of each matrix of an array.
fn compute_product_stack<T: Real>(
    reflections: &CowArray<T, IxDyn>,
    factors: &CowArray<T, IxDyn>,
) -> PyResult<ArrayD<T>> {
    let stack = MatrixStack::from_array("householder_product", reflections)?;
    let (rows, columns) = (stack.rows, stack.columns);
    let factor_shape = factors.shape();
    let factor_count = factor_shape.last().copied();
    let valid_shapes = factor_count.is_some_and(|count| {
        factor_shape[..factor_shape.len() - 1] == stack.batch_shape[..] && count <= columns
    });
    if !valid_shapes || columns > rows {
        return Err(create_invalid_parameter_error(
            "householder_product",
            format!(
                "The shapes {:?} and {:?} do not satisfy m >= n >= k with equal batch dimensions.",
                reflections.shape(),
                factor_shape
            ),
        ));
    }
    let factor_count = factor_count.unwrap_or(0);
    let factor_values = super::copy_to_standard_layout(factors.view())
        .into_raw_vec_and_offset()
        .0;
    let mut result = MatrixStack::zeros(&stack.batch_shape, rows, columns);
    for index in 0..stack.matrix_count() {
        let source = &stack.values[index * rows * columns..(index + 1) * rows * columns];
        let destination = &mut result.values[index * rows * columns..(index + 1) * rows * columns];
        for diagonal in 0..columns {
            destination[diagonal * columns + diagonal] = T::one();
        }
        // The reflections are applied from the last to the first to the identity matrix.
        for step in (0..factor_count).rev() {
            let factor = factor_values[index * factor_count + step];
            for column in 0..columns {
                // The product of the reflection vector with the column of the result.
                let mut projection = destination[step * columns + column];
                for row in step + 1..rows {
                    projection +=
                        source[row * columns + step] * destination[row * columns + column];
                }
                let scale = factor * projection;
                destination[step * columns + column] -= scale;
                for row in step + 1..rows {
                    destination[row * columns + column] -= scale * source[row * columns + step];
                }
            }
        }
    }
    Ok(result.into_array())
}

#[cfg(test)]
mod tests {
    //! Tests for the `qr` and `householder_product` primitives.

    use super::{HouseholderProduct, Qr};
    use crate::dtype::DynValue;
    use ndarray::array;
    use pyo3::PyResult;
    use pyo3::exceptions::PyNotImplementedError;
    use pyo3::exceptions::{PyTypeError, PyValueError};
    use pyo3::prelude::{PyDictMethods, Python};
    use pyo3::types::PyDict;

    /// Check that a result is an error of the given exception type.
    fn assert_error<T: std::fmt::Debug, E: pyo3::type_object::PyTypeInfo>(result: PyResult<T>) {
        Python::attach(|py| assert!(result.unwrap_err().is_instance_of::<E>(py)));
    }

    /// The `qr` primitive rejects dtypes that are not floating point.
    #[test]
    fn qr_rejects_integers() {
        let integers = DynValue::I32(array![[1i32]].into_dyn().into());
        assert_error::<_, PyTypeError>(
            Qr {
                full_matrices: true,
            }
            .evaluate(&integers),
        );
    }

    /// The `householder_product` primitive supports `float32` and checks its operands.
    #[test]
    fn householder_product_checks_operands() {
        let reflections = DynValue::F32(
            array![[1.0f32, 0.0], [0.5, 1.0], [0.25, 0.5]]
                .into_dyn()
                .into(),
        );
        let factors = DynValue::F32(array![1.0f32, 1.0].into_dyn().into());
        assert!(HouseholderProduct.evaluate(&reflections, &factors).is_ok());
        let scalar = DynValue::F32(ndarray::arr0(1.0f32).into_dyn().into());
        assert_error::<_, PyValueError>(HouseholderProduct.evaluate(&reflections, &scalar));
        let too_many = DynValue::F32(array![1.0f32, 1.0, 1.0].into_dyn().into());
        assert_error::<_, PyValueError>(HouseholderProduct.evaluate(&reflections, &too_many));
        let wide = DynValue::F32(
            array![[1.0f32, 0.0, 0.0], [0.5, 1.0, 0.0]]
                .into_dyn()
                .into(),
        );
        assert_error::<_, PyValueError>(HouseholderProduct.evaluate(&wide, &factors));
        let double = DynValue::F64(array![1.0f64, 1.0].into_dyn().into());
        assert_error::<_, PyTypeError>(HouseholderProduct.evaluate(&reflections, &double));
    }

    /// The `qr` primitive does not support pivoting.
    #[test]
    fn qr_parse_rejects_pivoting() {
        Python::attach(|py| {
            let parameters = PyDict::new(py);
            parameters.set_item("full_matrices", false).unwrap();
            parameters.set_item("pivoting", true).unwrap();
            let error = Qr::parse(&parameters).unwrap_err();
            assert!(error.is_instance_of::<PyNotImplementedError>(py));
            parameters.set_item("pivoting", false).unwrap();
            assert!(!Qr::parse(&parameters).unwrap().full_matrices);
        });
    }
}
