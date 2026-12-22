//! The `dot_general` primitive, which contracts and batches dimensions of two operands.
//!
//! The primitive moves the batch dimensions of both operands to the front. The contracting
//! dimensions move to the end of the left operand and in front of the free dimensions of the right
//! operand. After this each batch element is one matrix product. The product of floating point
//! matrices uses `faer`, and the product of integer matrices is a loop with the wrapping arithmetic
//! of XLA.

use std::borrow::Cow;

use faer::{Accum, MatMut, MatRef, Par, linalg::matmul::matmul};
use ndarray::{ArrayD, CowArray, IxDyn};
use num_complex::Complex;
use pyo3::{PyResult, prelude::*, types::PyDict};

use super::arithmetic::XlaArithmetic;
use super::conversion::ConvertElementType;
use super::matrix::Real;
use super::{copy_to_standard_layout, create_invalid_parameter_error};
use crate::dtype::{
    DType, DynValue, create_unsupported_dtype_error, create_unsupported_dtypes_error,
};
use crate::parse::parse_parameter;

/// The number of multiply-add operations from which the product of two matrices uses all threads.
const PARALLEL_PRODUCT_SIZE: usize = 1 << 23;

/// The dimension numbers of a `dot_general` primitive.
type DimensionNumbers = ((Vec<usize>, Vec<usize>), (Vec<usize>, Vec<usize>));

/// The `dot_general` primitive.
///
/// The `precision` parameter of JAX has no effect, because the products use the full precision of
/// the dtype.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DotGeneral {
    /// The contracting dimensions of the left operand.
    pub left_contracting: Box<[usize]>,
    /// The contracting dimensions of the right operand.
    pub right_contracting: Box<[usize]>,
    /// The batch dimensions of the left operand.
    pub left_batch: Box<[usize]>,
    /// The batch dimensions of the right operand.
    pub right_batch: Box<[usize]>,
    /// The dtype of the result. If it is `None`, the result has the dtype of the operands.
    pub preferred_element_type: Option<DType>,
}

impl DotGeneral {
    /// Read the `dimension_numbers` and `preferred_element_type` parameters.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        let ((left_contracting, right_contracting), (left_batch, right_batch)): DimensionNumbers =
            parse_parameter(parameters, "dimension_numbers")?;
        Ok(DotGeneral {
            left_contracting: left_contracting.into(),
            right_contracting: right_contracting.into(),
            left_batch: left_batch.into(),
            right_batch: right_batch.into(),
            preferred_element_type: parse_parameter(parameters, "preferred_element_type")?,
        })
    }

    /// Compute the product of two operands.
    pub fn evaluate<'r>(&self, left: &DynValue, right: &DynValue) -> PyResult<DynValue<'r>> {
        let layout = self.compute_layout(left.shape(), right.shape())?;
        let result_dtype = match self.preferred_element_type {
            Some(dtype) => dtype,
            None if left.dtype() == right.dtype() => left.dtype(),
            None => return Err(create_unsupported_dtypes_error("dot_general", left, right)),
        };
        // The products accumulate in the dtype of the result, so both operands are converted first.
        // A half-precision result accumulates in `float32` and is rounded at the end.
        let accumulation_dtype = if result_dtype.is_half() {
            DType::F32
        } else {
            result_dtype
        };
        let conversion = ConvertElementType {
            new_dtype: accumulation_dtype,
        };
        let left = conversion.evaluate(left);
        let right = conversion.evaluate(right);
        let (left, right) = (&left, &right);
        let result: PyResult<DynValue<'r>> = match (left, right) {
            (DynValue::F32(left), DynValue::F32(right)) => {
                Ok(DynValue::F32(layout.multiply_floats(left, right).into()))
            }
            (DynValue::F64(left), DynValue::F64(right)) => {
                Ok(DynValue::F64(layout.multiply_floats(left, right).into()))
            }
            (DynValue::C64(left), DynValue::C64(right)) => {
                Ok(DynValue::C64(layout.multiply_complex(left, right).into()))
            }
            (DynValue::C128(left), DynValue::C128(right)) => {
                Ok(DynValue::C128(layout.multiply_complex(left, right).into()))
            }
            (DynValue::I8(left), DynValue::I8(right)) => {
                Ok(DynValue::I8(layout.multiply_integers(left, right).into()))
            }
            (DynValue::I16(left), DynValue::I16(right)) => {
                Ok(DynValue::I16(layout.multiply_integers(left, right).into()))
            }
            (DynValue::I32(left), DynValue::I32(right)) => {
                Ok(DynValue::I32(layout.multiply_integers(left, right).into()))
            }
            (DynValue::I64(left), DynValue::I64(right)) => {
                Ok(DynValue::I64(layout.multiply_integers(left, right).into()))
            }
            (DynValue::U8(left), DynValue::U8(right)) => {
                Ok(DynValue::U8(layout.multiply_integers(left, right).into()))
            }
            (DynValue::U16(left), DynValue::U16(right)) => {
                Ok(DynValue::U16(layout.multiply_integers(left, right).into()))
            }
            (DynValue::U32(left), DynValue::U32(right)) => {
                Ok(DynValue::U32(layout.multiply_integers(left, right).into()))
            }
            (DynValue::U64(left), DynValue::U64(right)) => {
                Ok(DynValue::U64(layout.multiply_integers(left, right).into()))
            }
            _ => Err(create_unsupported_dtype_error("dot_general", left)),
        };
        result.map(|value| value.narrow_to_half(result_dtype))
    }

    /// Check the dimension numbers against the operand shapes and compute the layout of the
    /// product.
    fn compute_layout(
        &self,
        left_shape: &[usize],
        right_shape: &[usize],
    ) -> PyResult<ProductLayout> {
        let check_dimensions = |name: &str,
                                dimensions: &[usize],
                                shape: &[usize]|
         -> PyResult<()> {
            for (position, &dimension) in dimensions.iter().enumerate() {
                if dimension >= shape.len() || dimensions[..position].contains(&dimension) {
                    return Err(create_invalid_parameter_error(
                        "dot_general",
                        format!(
                            "The {name} dimensions {dimensions:?} are not unique dimensions of an \
                             operand with {} dimensions.",
                            shape.len()
                        ),
                    ));
                }
            }
            Ok(())
        };
        check_dimensions("left contracting", &self.left_contracting, left_shape)?;
        check_dimensions("right contracting", &self.right_contracting, right_shape)?;
        check_dimensions("left batch", &self.left_batch, left_shape)?;
        check_dimensions("right batch", &self.right_batch, right_shape)?;
        if self.left_contracting.len() != self.right_contracting.len()
            || self.left_batch.len() != self.right_batch.len()
        {
            return Err(create_invalid_parameter_error(
                "dot_general",
                "Both operands need the same number of contracting and of batch dimensions."
                    .to_string(),
            ));
        }
        let sizes_differ = |left: &[usize], right: &[usize]| {
            left.iter()
                .zip(right)
                .any(|(&left_dimension, &right_dimension)| {
                    left_shape[left_dimension] != right_shape[right_dimension]
                })
        };
        if sizes_differ(&self.left_contracting, &self.right_contracting)
            || sizes_differ(&self.left_batch, &self.right_batch)
        {
            return Err(create_invalid_parameter_error(
                "dot_general",
                format!(
                    "The operand shapes {left_shape:?} and {right_shape:?} do not match along the \
                     contracting or batch dimensions."
                ),
            ));
        }
        let free_dimensions = |shape: &[usize], contracting: &[usize], batch: &[usize]| {
            (0..shape.len())
                .filter(|dimension| !contracting.contains(dimension) && !batch.contains(dimension))
                .collect::<Vec<_>>()
        };
        let left_free = free_dimensions(left_shape, &self.left_contracting, &self.left_batch);
        let right_free = free_dimensions(right_shape, &self.right_contracting, &self.right_batch);
        let size_of = |shape: &[usize], dimensions: &[usize]| -> usize {
            dimensions
                .iter()
                .map(|&dimension| shape[dimension])
                .product()
        };
        let mut result_shape: Vec<usize> = self
            .left_batch
            .iter()
            .map(|&dimension| left_shape[dimension])
            .collect();
        result_shape.extend(left_free.iter().map(|&dimension| left_shape[dimension]));
        result_shape.extend(right_free.iter().map(|&dimension| right_shape[dimension]));
        Ok(ProductLayout {
            batch_count: size_of(left_shape, &self.left_batch),
            row_count: size_of(left_shape, &left_free),
            inner_count: size_of(left_shape, &self.left_contracting),
            column_count: size_of(right_shape, &right_free),
            left_order: [&self.left_batch[..], &left_free, &self.left_contracting].concat(),
            right_order: [&self.right_batch[..], &self.right_contracting, &right_free].concat(),
            result_shape,
        })
    }
}

/// The sizes and axis orders that reduce a `dot_general` to a batch of matrix products.
#[derive(Debug)]
struct ProductLayout {
    /// The number of batch elements, which is the product of the batch dimensions.
    batch_count: usize,
    /// The number of rows of each left matrix, which is the product of the free dimensions.
    row_count: usize,
    /// The number of columns of each left matrix, which is the product of the contracting
    /// dimensions.
    inner_count: usize,
    /// The number of columns of each right matrix, which is the product of the free dimensions.
    column_count: usize,
    /// The order of the axes of the left operand: batch, free and contracting dimensions.
    left_order: Vec<usize>,
    /// The order of the axes of the right operand: batch, contracting and free dimensions.
    right_order: Vec<usize>,
    /// The shape of the result: batch, left free and right free dimensions.
    result_shape: Vec<usize>,
}

impl ProductLayout {
    /// Copy the operands to row-major blocks of matrices. The blocks are
    /// `batch_count` matrices of `row_count` by `inner_count` and of `inner_count` by
    /// `column_count`.
    fn arrange_operands<'a, T: Clone>(
        &self,
        left: &'a CowArray<T, IxDyn>,
        right: &'a CowArray<T, IxDyn>,
    ) -> (Cow<'a, [T]>, Cow<'a, [T]>) {
        // An operand that already has the arranged order is borrowed and not copied.
        let arrange = |operand: &'a CowArray<T, IxDyn>, order: &[usize]| {
            let permuted = operand.view().permuted_axes(order.to_vec());
            match permuted.to_slice() {
                Some(slice) => Cow::Borrowed(slice),
                None => Cow::Owned(
                    copy_to_standard_layout(permuted)
                        .into_raw_vec_and_offset()
                        .0,
                ),
            }
        };
        (
            arrange(left, &self.left_order),
            arrange(right, &self.right_order),
        )
    }

    /// Return the result array with the given row-major elements.
    fn create_result_array<T>(&self, values: Vec<T>) -> ArrayD<T> {
        ArrayD::from_shape_vec(IxDyn(&self.result_shape), values)
            .expect("The product has one element for each index of its shape.")
    }

    /// Multiply complex operands with four products of the real and imaginary parts, which `faer`
    /// computes.
    fn multiply_complex<T: Real>(
        &self,
        left: &CowArray<Complex<T>, IxDyn>,
        right: &CowArray<Complex<T>, IxDyn>,
    ) -> ArrayD<Complex<T>> {
        let split = |array: &CowArray<Complex<T>, IxDyn>| {
            (
                CowArray::from(array.mapv(|element| element.re)),
                CowArray::from(array.mapv(|element| element.im)),
            )
        };
        let ((left_real, left_imaginary), (right_real, right_imaginary)) =
            (split(left), split(right));
        let real_real = self.multiply_floats(&left_real, &right_real);
        let imaginary_imaginary = self.multiply_floats(&left_imaginary, &right_imaginary);
        let real_imaginary = self.multiply_floats(&left_real, &right_imaginary);
        let imaginary_real = self.multiply_floats(&left_imaginary, &right_real);
        let mut result = ArrayD::from_elem(real_real.raw_dim(), Complex::new(T::zero(), T::zero()));
        ndarray::Zip::from(&mut result)
            .and(&real_real)
            .and(&imaginary_imaginary)
            .and(&real_imaginary)
            .and(&imaginary_real)
            .for_each(|element, &rr, &ii, &ri, &ir| *element = Complex::new(rr - ii, ri + ir));
        result
    }

    /// Multiply floating point operands with `faer`.
    fn multiply_floats<T: Real>(
        &self,
        left: &CowArray<T, IxDyn>,
        right: &CowArray<T, IxDyn>,
    ) -> ArrayD<T> {
        let (rows, inner, columns) = (self.row_count, self.inner_count, self.column_count);
        let (left_values, right_values) = self.arrange_operands(left, right);
        let mut values = vec![T::zero(); self.batch_count * rows * columns];
        // The result of an empty contraction is the sum of no products, which is zero.
        if !values.is_empty() && inner > 0 {
            let parallelism = if rows * inner * columns >= PARALLEL_PRODUCT_SIZE {
                Par::rayon(0)
            } else {
                Par::Seq
            };
            for (batch, result) in values.chunks_mut(rows * columns).enumerate() {
                let left_matrix = MatRef::from_row_major_slice(
                    &left_values[batch * rows * inner..(batch + 1) * rows * inner],
                    rows,
                    inner,
                );
                let right_matrix = MatRef::from_row_major_slice(
                    &right_values[batch * inner * columns..(batch + 1) * inner * columns],
                    inner,
                    columns,
                );
                matmul(
                    MatMut::from_row_major_slice_mut(result, rows, columns),
                    Accum::Replace,
                    left_matrix,
                    right_matrix,
                    T::one(),
                    parallelism,
                );
            }
        }
        self.create_result_array(values)
    }

    /// Multiply integer operands with the wrapping arithmetic of XLA.
    fn multiply_integers<T: XlaArithmetic + num_traits::Zero>(
        &self,
        left: &CowArray<T, IxDyn>,
        right: &CowArray<T, IxDyn>,
    ) -> ArrayD<T> {
        let (rows, inner, columns) = (self.row_count, self.inner_count, self.column_count);
        let (left_values, right_values) = self.arrange_operands(left, right);
        let mut values = vec![T::zero(); self.batch_count * rows * columns];
        if !values.is_empty() {
            for (batch, result) in values.chunks_mut(rows * columns).enumerate() {
                let left_matrix = &left_values[batch * rows * inner..(batch + 1) * rows * inner];
                let right_matrix =
                    &right_values[batch * inner * columns..(batch + 1) * inner * columns];
                // The loop order keeps the reads and the writes of the inner loop contiguous.
                for (row, result_row) in result.chunks_mut(columns).enumerate() {
                    for (index, &left_element) in left_matrix[row * inner..(row + 1) * inner]
                        .iter()
                        .enumerate()
                    {
                        let right_row = &right_matrix[index * columns..(index + 1) * columns];
                        for (accumulator, &right_element) in result_row.iter_mut().zip(right_row) {
                            *accumulator = accumulator.xla_add(left_element.xla_mul(right_element));
                        }
                    }
                }
            }
        }
        self.create_result_array(values)
    }
}

#[cfg(test)]
mod tests {
    //! Tests for the `dot_general` primitive.

    use super::DotGeneral;
    use crate::dtype::DynValue;
    use ndarray::array;
    use pyo3::PyResult;
    use pyo3::exceptions::{PyTypeError, PyValueError};
    use pyo3::prelude::Python;

    /// Check that a result is an error of the given exception type.
    fn assert_error<T: std::fmt::Debug, E: pyo3::type_object::PyTypeInfo>(result: PyResult<T>) {
        Python::attach(|py| assert!(result.unwrap_err().is_instance_of::<E>(py)));
    }

    /// Create the primitive for a matrix product with the given contracting dimensions.
    fn product(
        left: &[usize],
        right: &[usize],
        left_batch: &[usize],
        right_batch: &[usize],
    ) -> DotGeneral {
        DotGeneral {
            left_contracting: left.into(),
            right_contracting: right.into(),
            left_batch: left_batch.into(),
            right_batch: right_batch.into(),
            preferred_element_type: None,
        }
    }

    /// The primitive rejects dimension numbers and operands that do not fit.
    #[test]
    fn evaluate_checks_operands() {
        let matrix = DynValue::F64(array![[1.0f64, 2.0], [3.0, 4.0]].into_dyn().into());
        let vector = DynValue::F64(array![1.0f64, 2.0, 3.0].into_dyn().into());
        let integers = DynValue::I32(array![[1i32, 2], [3, 4]].into_dyn().into());
        let booleans = DynValue::Bool(array![[true, false], [false, true]].into_dyn().into());
        // The dimension is out of range.
        assert_error::<_, PyValueError>(product(&[2], &[0], &[], &[]).evaluate(&matrix, &matrix));
        // The dimension is repeated.
        assert_error::<_, PyValueError>(
            product(&[0, 0], &[0, 1], &[], &[]).evaluate(&matrix, &matrix),
        );
        // The counts of contracting dimensions differ.
        assert_error::<_, PyValueError>(product(&[1], &[], &[], &[]).evaluate(&matrix, &matrix));
        // The sizes of the contracting dimensions differ.
        assert_error::<_, PyValueError>(product(&[1], &[0], &[], &[]).evaluate(&matrix, &vector));
        // The dtypes differ and the primitive has no preferred element type.
        assert_error::<_, PyTypeError>(product(&[1], &[0], &[], &[]).evaluate(&matrix, &integers));
        // The dtype has no product.
        assert_error::<_, PyTypeError>(
            product(&[1], &[0], &[], &[]).evaluate(&booleans, &booleans),
        );
    }
}
