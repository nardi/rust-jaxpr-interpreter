//! Helpers that convert between arrays with batch dimensions and `faer` matrices.
//!
//! The linear algebra primitives treat the last two dimensions of an array as a matrix and all
//! leading dimensions as batch dimensions. This module contains `MatrixStack`, which stores the
//! matrices of one array as contiguous row-major blocks, and the `Real` trait for the dtypes that
//! `faer` supports.

use faer::{MatRef, Par, set_global_parallelism, traits::RealField};
use ndarray::{ArrayD, CowArray, IxDyn};
use num_traits::Float;
use pyo3::PyResult;

use super::{copy_to_standard_layout, invalid_parameter};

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
            other => Err($crate::dtype::unsupported_dtype_error(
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
            return Err(invalid_parameter(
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
/// parallel ones, which become slower when other `faer` operations run before them. The setting
/// is global in `faer` and does not change the results.
pub fn use_sequential_decompositions() {
    set_global_parallelism(Par::Seq);
}
