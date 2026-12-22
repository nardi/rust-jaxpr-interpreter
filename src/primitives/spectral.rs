//! The primitives `eigh` and `svd`, which compute spectral decompositions.

use faer::{
    Side,
    linalg::solvers::{SelfAdjointEigen, Svd as FaerSvd},
};
use ndarray::{ArrayD, CowArray, IxDyn};
use pyo3::{PyResult, exceptions::PyNotImplementedError, prelude::*, types::PyDict};

use super::create_invalid_parameter_error;
use super::matrix::{
    MatrixStack, Real, dispatch_real, use_sequential_decompositions, write_row_major,
};
use crate::dtype::DynValue;
use crate::parse::parse_parameter;

/// Raise a `NotImplementedError` if a parameter that oxijax does not support has a value.
pub(super) fn require_none(
    primitive: &str,
    parameters: &Bound<'_, PyDict>,
    name: &str,
) -> PyResult<()> {
    let value = parameters.as_any().get_item(name)?;
    if value.is_none() {
        Ok(())
    } else {
        Err(PyNotImplementedError::new_err(format!(
            "The primitive `{primitive}` supports only `None` for the parameter `{name}` in oxijax."
        )))
    }
}

/// Store an eigendecomposition in row-major blocks, or NaN if the decomposition failed.
pub(crate) fn store_eigendecomposition<T: Real>(
    decomposition: Option<SelfAdjointEigen<T>>,
    vector_block: &mut [T],
    value_block: &mut [T],
) {
    let Some(decomposition) = decomposition else {
        vector_block.fill(T::nan());
        value_block.fill(T::nan());
        return;
    };
    write_row_major(decomposition.U(), vector_block);
    for (position, value) in value_block.iter_mut().enumerate() {
        *value = decomposition.S().column_vector()[position];
    }
}

/// Store singular values in a block, or NaN if the computation failed.
pub(crate) fn store_singular_values<T: Real>(values: Option<Vec<T>>, singular_block: &mut [T]) {
    match values {
        Some(values) => singular_block.copy_from_slice(&values),
        None => singular_block.fill(T::nan()),
    }
}

/// Store a singular value decomposition in row-major blocks, or NaN if the decomposition failed.
pub(crate) fn store_singular_decomposition<T: Real>(
    decomposition: Option<FaerSvd<T>>,
    u_block: &mut [T],
    vt_block: &mut [T],
    singular_block: &mut [T],
) {
    let Some(factors) = decomposition else {
        u_block.fill(T::nan());
        vt_block.fill(T::nan());
        singular_block.fill(T::nan());
        return;
    };
    write_row_major(factors.U(), u_block);
    write_row_major(factors.V().transpose(), vt_block);
    for (position, value) in singular_block.iter_mut().enumerate() {
        *value = factors.S().column_vector()[position];
    }
}

/// The `eigh` primitive, which computes the eigendecomposition of symmetric matrices.
///
/// The primitive reads only the lower triangle of each matrix if `lower` is true, and only the
/// upper triangle otherwise. The outputs are the eigenvectors in the columns of a matrix and the
/// eigenvalues in ascending order. The sign of an eigenvector can differ from the results of other
/// libraries. If the algorithm does not converge, all outputs for that matrix are NaN.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Eigh {
    /// If true, the lower triangle of each matrix is read.
    pub lower: bool,
}

impl Eigh {
    /// Read the `lower` parameter and check the parameters that oxijax does not support.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        require_none("eigh", parameters, "subset_by_index")?;
        require_none("eigh", parameters, "algorithm")?;
        Ok(Eigh {
            lower: parse_parameter(parameters, "lower")?,
        })
    }

    /// Decompose each matrix in the last two dimensions of the operand.
    pub fn evaluate<'r>(&self, operand: &DynValue) -> PyResult<Vec<DynValue<'r>>> {
        dispatch_real!("eigh", operand, |array| self.decompose_stack(array))
    }

    /// Decompose each matrix of an array and return the eigenvectors and the eigenvalues.
    fn decompose_stack<T: Real>(&self, array: &CowArray<T, IxDyn>) -> PyResult<Vec<ArrayD<T>>> {
        let stack = MatrixStack::from_array("eigh", array)?;
        let size = stack.rows;
        if size != stack.columns {
            return Err(create_invalid_parameter_error(
                "eigh",
                format!(
                    "The matrices must be square, but they have {} rows and {} columns.",
                    stack.rows, stack.columns
                ),
            ));
        }
        use_sequential_decompositions();
        let side = if self.lower { Side::Lower } else { Side::Upper };
        let mut vectors = MatrixStack::zeros(&stack.batch_shape, size, size);
        let mut values = vec![T::zero(); stack.matrix_count() * size];
        for index in 0..stack.matrix_count() {
            let vector_block = &mut vectors.values[index * size * size..(index + 1) * size * size];
            let value_block = &mut values[index * size..(index + 1) * size];
            if size == 0 {
                continue;
            }
            let decomposition = stack.matrix(index).self_adjoint_eigen(side).ok();
            store_eigendecomposition(decomposition, vector_block, value_block);
        }
        let mut value_shape = stack.batch_shape.clone();
        value_shape.push(size);
        let values = ArrayD::from_shape_vec(IxDyn(&value_shape), values)
            .expect("The eigenvalues have one element for each index of their shape.");
        Ok(vec![vectors.into_array(), values])
    }
}

/// The `svd` primitive, which computes the singular value decomposition `A = U S V^T`.
///
/// The outputs are the singular values in descending order, and if `compute_uv` is true, `U` and
/// `V^T`. If `full_matrices` is false, `U` has `min(m, n)` columns and `V^T` has `min(m, n)` rows.
/// The signs of the singular vectors can differ from the results of other libraries. If the
/// algorithm does not converge, all outputs for that matrix are NaN.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Svd {
    /// If true, `U` and `V^T` are square.
    pub full_matrices: bool,
    /// If true, the primitive returns `U` and `V^T` in addition to the singular values.
    pub compute_uv: bool,
}

impl Svd {
    /// Read the `full_matrices` and `compute_uv` parameters and check the unsupported ones.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        require_none("svd", parameters, "subset_by_index")?;
        require_none("svd", parameters, "algorithm")?;
        Ok(Svd {
            full_matrices: parse_parameter(parameters, "full_matrices")?,
            compute_uv: parse_parameter(parameters, "compute_uv")?,
        })
    }

    /// Return the number of outputs of the primitive.
    pub fn output_count(&self) -> usize {
        if self.compute_uv { 3 } else { 1 }
    }

    /// Decompose each matrix in the last two dimensions of the operand.
    pub fn evaluate<'r>(&self, operand: &DynValue) -> PyResult<Vec<DynValue<'r>>> {
        dispatch_real!("svd", operand, |array| self.decompose_stack(array))
    }

    /// Decompose each matrix of an array and return the singular values, `U` and `V^T`.
    fn decompose_stack<T: Real>(&self, array: &CowArray<T, IxDyn>) -> PyResult<Vec<ArrayD<T>>> {
        let stack = MatrixStack::from_array("svd", array)?;
        let (rows, columns) = (stack.rows, stack.columns);
        let size = rows.min(columns);
        use_sequential_decompositions();
        let (u_columns, vt_rows) = if self.full_matrices {
            (rows, columns)
        } else {
            (size, size)
        };
        let mut singular = vec![T::zero(); stack.matrix_count() * size];
        let mut u = MatrixStack::zeros(&stack.batch_shape, rows, u_columns);
        let mut vt = MatrixStack::zeros(&stack.batch_shape, vt_rows, columns);
        for index in 0..stack.matrix_count() {
            let u_block = &mut u.values[index * rows * u_columns..(index + 1) * rows * u_columns];
            let vt_block =
                &mut vt.values[index * vt_rows * columns..(index + 1) * vt_rows * columns];
            let singular_block = &mut singular[index * size..(index + 1) * size];
            if size == 0 {
                // A matrix without elements has identity matrices as square factors.
                for diagonal in 0..u_columns.min(rows) {
                    u_block[diagonal * u_columns + diagonal] = T::one();
                }
                for diagonal in 0..vt_rows.min(columns) {
                    vt_block[diagonal * columns + diagonal] = T::one();
                }
                continue;
            }
            let matrix = stack.matrix(index);
            if !self.compute_uv {
                store_singular_values(matrix.singular_values().ok(), singular_block);
                continue;
            }
            let decomposition = if self.full_matrices {
                matrix.svd()
            } else {
                matrix.thin_svd()
            };
            store_singular_decomposition(decomposition.ok(), u_block, vt_block, singular_block);
        }
        let mut singular_shape = stack.batch_shape.clone();
        singular_shape.push(size);
        let singular = ArrayD::from_shape_vec(IxDyn(&singular_shape), singular)
            .expect("The singular values have one element for each index of their shape.");
        if self.compute_uv {
            Ok(vec![singular, u.into_array(), vt.into_array()])
        } else {
            Ok(vec![singular])
        }
    }
}

#[cfg(test)]
mod tests {
    //! Tests for the `eigh` and `svd` primitives.

    use super::{
        Eigh, Svd, require_none, store_eigendecomposition, store_singular_decomposition,
        store_singular_values,
    };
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

    /// `require_none` accepts a parameter that is `None`, and raises `NotImplementedError` for
    /// another value.
    #[test]
    fn require_none_rejects_a_parameter_with_a_value() {
        Python::initialize();
        Python::attach(|py| {
            let parameters = PyDict::new(py);
            parameters.set_item("algorithm", py.None()).unwrap();
            parameters.set_item("subset_by_index", (0, 1)).unwrap();
            assert!(require_none("svd", &parameters, "algorithm").is_ok());
            let error = require_none("svd", &parameters, "subset_by_index").unwrap_err();
            assert!(error.is_instance_of::<pyo3::exceptions::PyNotImplementedError>(py));
        });
    }

    /// The `eigh` primitive supports `float32` and rejects other shapes and dtypes.
    #[test]
    fn eigh_checks_operand() {
        let matrix = DynValue::F32(array![[2.0f32, 1.0], [1.0, 2.0]].into_dyn().into());
        let results = Eigh { lower: false }.evaluate(&matrix).unwrap();
        assert!(matches!(
            &results[1],
            DynValue::F32(values) if (values[0] - 1.0).abs() < 1e-5
        ));
        let rectangular = DynValue::F32(array![[1.0f32, 2.0, 3.0]].into_dyn().into());
        assert_error::<_, PyValueError>(Eigh { lower: true }.evaluate(&rectangular));
        let integers = DynValue::I32(array![[1i32]].into_dyn().into());
        assert_error::<_, PyTypeError>(Eigh { lower: true }.evaluate(&integers));
    }

    /// The `svd` primitive supports `float32` with and without singular vectors.
    #[test]
    fn svd_supports_float32() {
        let matrix = DynValue::F32(array![[3.0f32, 0.0], [0.0, 1.0]].into_dyn().into());
        for compute_uv in [false, true] {
            let svd = Svd {
                full_matrices: false,
                compute_uv,
            };
            let results = svd.evaluate(&matrix).unwrap();
            assert_eq!(results.len(), svd.output_count());
        }
        let integers = DynValue::I32(array![[1i32]].into_dyn().into());
        let svd = Svd {
            full_matrices: false,
            compute_uv: true,
        };
        assert_error::<_, PyTypeError>(svd.evaluate(&integers));
        let vector = DynValue::F32(array![1.0f32].into_dyn().into());
        assert_error::<_, PyValueError>(svd.evaluate(&vector));
    }

    /// Every output block contains NaN after a failed decomposition.
    #[test]
    fn failed_decompositions_give_nan() {
        let mut vectors = [0.0f64; 4];
        let mut values = [0.0f64; 2];
        store_eigendecomposition::<f64>(None, &mut vectors, &mut values);
        assert!(vectors.iter().chain(&values).all(|value| value.is_nan()));
        let mut singular = [0.0f64; 2];
        store_singular_values::<f64>(None, &mut singular);
        assert!(singular.iter().all(|value| value.is_nan()));
        let mut vt = [0.0f64; 4];
        let mut u = [0.0f64; 4];
        store_singular_decomposition::<f64>(None, &mut u, &mut vt, &mut singular);
        assert!(
            u.iter()
                .chain(&vt)
                .chain(&singular)
                .all(|value| value.is_nan())
        );
    }

    /// The parameters `algorithm` and `subset_by_index` must be `None`.
    #[test]
    fn parse_rejects_unsupported_parameters() {
        Python::attach(|py| {
            let parameters = PyDict::new(py);
            parameters.set_item("lower", true).unwrap();
            parameters.set_item("full_matrices", false).unwrap();
            parameters.set_item("compute_uv", true).unwrap();
            parameters.set_item("subset_by_index", py.None()).unwrap();
            parameters.set_item("algorithm", py.None()).unwrap();
            assert!(Eigh::parse(&parameters).unwrap().lower);
            assert!(Svd::parse(&parameters).unwrap().compute_uv);
            parameters.set_item("algorithm", 1).unwrap();
            assert!(
                Eigh::parse(&parameters)
                    .unwrap_err()
                    .is_instance_of::<PyNotImplementedError>(py)
            );
            assert!(
                Svd::parse(&parameters)
                    .unwrap_err()
                    .is_instance_of::<PyNotImplementedError>(py)
            );
            parameters.set_item("algorithm", py.None()).unwrap();
            parameters.set_item("subset_by_index", (0, 1)).unwrap();
            assert!(
                Eigh::parse(&parameters)
                    .unwrap_err()
                    .is_instance_of::<PyNotImplementedError>(py)
            );
        });
    }
}
