//! Helpers that convert between arrays with batch dimensions and `faer` matrices.
//!
//! In the linear algebra primitives, the last two dimensions of an array are the dimensions of a
//! matrix and all leading dimensions as batch dimensions. This module contains `MatrixStack`, which
//! stores the matrices of one array as contiguous row-major blocks, and the `Real` trait for the
//! dtypes that `faer` supports.

use faer::{MatRef, Par, set_global_parallelism, traits::RealField};
use ndarray::{ArrayD, CowArray, IxDyn};
use num_traits::Float;
use pyo3::PyResult;

use super::{copy_to_standard_layout, create_invalid_parameter_error};

/// A floating point element type that `faer` supports.
pub trait Real: RealField + Float + std::fmt::Debug {}

impl Real for f32 {}
impl Real for f64 {}

/// Dispatch a body over the `float32` and `float64` variants of a value.
///
/// The body must return a `PyResult<Vec<ArrayD<T>>>` for the element type `T` of the array. The
/// macro wraps each returned array in the variant of the operand. Another dtype raises a
/// `TypeError` that names the primitive.
macro_rules! dispatch_real {
    ($primitive_name:expr, $value:expr, |$array:ident| $body:expr) => {
        match $value {
            $crate::dtype::DynValue::F32($array) => ($body).map(|arrays| {
                arrays
                    .into_iter()
                    .map(|array| $crate::dtype::DynValue::F32(array.into()))
                    .collect::<Vec<_>>()
            }),
            $crate::dtype::DynValue::F64($array) => ($body).map(|arrays| {
                arrays
                    .into_iter()
                    .map(|array| $crate::dtype::DynValue::F64(array.into()))
                    .collect::<Vec<_>>()
            }),
            other => Err($crate::dtype::create_unsupported_dtype_error(
                $primitive_name,
                other,
            )),
        }
    };
}

pub(super) use dispatch_real;

/// The matrices in the last two dimensions of an array, stored as contiguous row-major blocks.
#[derive(Debug, Clone)]
pub struct MatrixStack<T> {
    /// The leading dimensions, which are not part of a matrix.
    pub batch_shape: Vec<usize>,
    /// The number of rows of each matrix.
    pub rows: usize,
    /// The number of columns of each matrix.
    pub columns: usize,
    /// The elements of all matrices. Each matrix is a contiguous block in row-major order.
    pub values: Vec<T>,
}

impl<T: Clone> MatrixStack<T> {
    /// Copy an array with at least two dimensions to a `MatrixStack`.
    pub fn from_array(primitive_name: &str, array: &CowArray<T, IxDyn>) -> PyResult<Self> {
        let shape = array.shape();
        if shape.len() < 2 {
            return Err(create_invalid_parameter_error(
                primitive_name,
                format!(
                    "The operand has {} dimensions, but a matrix needs at least 2.",
                    shape.len()
                ),
            ));
        }
        let (batch_shape, matrix_shape) = shape.split_at(shape.len() - 2);
        let (rows, columns) = (matrix_shape[0], matrix_shape[1]);
        let (batch_shape, values) = (
            batch_shape.to_vec(),
            copy_to_standard_layout(array.view())
                .into_raw_vec_and_offset()
                .0,
        );
        Ok(MatrixStack {
            batch_shape,
            rows,
            columns,
            values,
        })
    }

    /// Create a `MatrixStack` of zero-filled matrices that has the given shape.
    pub fn zeros(batch_shape: &[usize], rows: usize, columns: usize) -> Self
    where
        T: num_traits::Zero,
    {
        let count: usize = batch_shape.iter().product();
        MatrixStack {
            batch_shape: batch_shape.to_vec(),
            rows,
            columns,
            values: vec![T::zero(); count * rows * columns],
        }
    }

    /// Return the number of matrices.
    pub fn matrix_count(&self) -> usize {
        self.batch_shape.iter().product()
    }

    /// Return the number of elements in each matrix.
    pub fn matrix_size(&self) -> usize {
        self.rows * self.columns
    }

    /// Convert the stack to an array with the shape of the batch followed by the matrix shape.
    pub fn into_array(self) -> ArrayD<T> {
        let mut shape = self.batch_shape;
        shape.push(self.rows);
        shape.push(self.columns);
        ArrayD::from_shape_vec(IxDyn(&shape), self.values)
            .expect("The stack has one element for each index of its shape.")
    }
}

impl<T: Real> MatrixStack<T> {
    /// Return a `faer` view of one matrix.
    pub fn matrix(&self, index: usize) -> MatRef<'_, T> {
        let size = self.matrix_size();
        MatRef::from_row_major_slice(
            &self.values[index * size..(index + 1) * size],
            self.rows,
            self.columns,
        )
    }
}

/// Copy a `faer` matrix into a row-major block.
pub fn write_row_major<T: Real>(matrix: MatRef<'_, T>, destination: &mut [T]) {
    let columns = matrix.ncols();
    for row in 0..matrix.nrows() {
        for column in 0..columns {
            destination[row * columns + column] = matrix[(row, column)];
        }
    }
}

/// Set the `faer` decompositions to run on one thread.
///
/// For matrices up to 256 by 256, the sequential decompositions have steadier run times than the
/// parallel ones. The parallel ones become slower when other `faer` operations run before them. The
/// setting is global in `faer` and does not change the results.
pub fn use_sequential_decompositions() {
    set_global_parallelism(Par::Seq);
}

#[cfg(test)]
mod tests {
    //! The tests convert arrays to `MatrixStack` values and back, and copy `faer` matrices into
    //! row-major blocks.

    use super::{
        ArrayD, CowArray, IxDyn, MatrixStack, Par, Real, use_sequential_decompositions,
        write_row_major,
    };
    use ndarray::array;
    use pyo3::exceptions::PyValueError;
    use pyo3::{PyErr, PyResult, Python};

    /// A `MatrixStack` splits the shape of an array into the batch shape and the matrix shape.
    #[test]
    fn matrix_stack_splits_batch_and_matrix_dimensions() {
        let array = CowArray::from(ArrayD::<f64>::zeros(IxDyn(&[2, 3, 4, 5])));
        let stack = MatrixStack::from_array("cholesky", &array).unwrap();
        assert_eq!(stack.batch_shape, [2, 3]);
        assert_eq!((stack.rows, stack.columns), (4, 5));
        assert_eq!(stack.matrix_count(), 6);
        assert_eq!(stack.matrix_size(), 20);
        assert_eq!(stack.values.len(), 120);
    }

    /// A `MatrixStack` rejects an array with fewer than two dimensions.
    #[test]
    fn matrix_stack_rejects_a_vector() {
        Python::initialize();
        Python::attach(|py| {
            let array = CowArray::from(array![1.0f32, 2.0].into_dyn());
            let error = MatrixStack::from_array("cholesky", &array).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }

    /// A `MatrixStack` of a transposed array stores the matrices in row-major order.
    #[test]
    fn matrix_stack_stores_a_transposed_array_in_row_major_order() {
        let transposed = array![[1.0f64, 2.0], [3.0, 4.0]].into_dyn().reversed_axes();
        let stack = MatrixStack::from_array("qr", &CowArray::from(transposed)).unwrap();
        assert_eq!(stack.values, [1.0, 3.0, 2.0, 4.0]);
        assert_eq!(stack.matrix(0)[(0, 1)], 3.0);
        assert_eq!(
            stack.into_array(),
            array![[1.0f64, 3.0], [2.0, 4.0]].into_dyn()
        );
    }

    /// The `zeros` function creates the matrices that its arguments describe.
    #[test]
    fn zeros_creates_zero_filled_matrices() {
        let stack = MatrixStack::<f32>::zeros(&[2], 3, 1);
        assert_eq!(stack.values, [0.0; 6]);
        assert_eq!(stack.into_array().shape(), [2, 3, 1]);
    }

    /// The `write_row_major` function copies a `faer` matrix into a block.
    #[test]
    fn write_row_major_copies_a_matrix_into_a_block() {
        let stack = MatrixStack::from_array(
            "lu",
            &CowArray::from(array![[1.0f64, 2.0, 3.0], [4.0, 5.0, 6.0]].into_dyn()),
        )
        .unwrap();
        let mut destination = [0.0; 6];
        write_row_major(stack.matrix(0), &mut destination);
        assert_eq!(destination, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    /// The `use_sequential_decompositions` function sets the global parallelism of `faer`.
    #[test]
    fn use_sequential_decompositions_sets_sequential_parallelism() {
        use_sequential_decompositions();
        assert!(matches!(faer::get_global_parallelism(), Par::Seq));
    }

    /// The `dispatch_real` macro keeps the variant and rejects other dtypes.
    #[test]
    fn dispatch_real_keeps_the_variant_and_rejects_other_dtypes() {
        use crate::dtype::DynValue;
        // A single call site, so that one closure body serves both inputs.
        fn copy_value<'a>(value: &'a DynValue<'a>) -> PyResult<Vec<DynValue<'a>>> {
            dispatch_real!("lu", value, |array| Ok::<_, PyErr>(vec![array.to_owned()]))
        }
        Python::initialize();
        let value = DynValue::F32(array![[1.0f32]].into_dyn().into());
        assert!(matches!(copy_value(&value).unwrap()[0], DynValue::F32(_)));
        let integers = DynValue::I32(array![[1]].into_dyn().into());
        assert!(copy_value(&integers).is_err());
    }

    /// The `Real` trait is implemented for `float32` and `float64`.
    #[test]
    fn real_is_implemented_for_both_float_types() {
        fn assert_real<T: Real>() {}
        assert_real::<f32>();
        assert_real::<f64>();
    }
}
