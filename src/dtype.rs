//! The dtypes that the interpreter supports, and `DynValue`, an array of one of these dtypes.
//!
//! This module also contains the dispatch macros, which apply a dtype-generic expression to the
//! array inside a `DynValue`. The primitive modules use them, so that each primitive states its
//! supported dtypes in one place.

use ndarray::{ArrayD, CowArray, IxDyn, Zip};
use numpy::{PyArrayDescr, PyArrayDescrMethods, PyArrayDyn};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
};

/// The element types (dtypes) supported by the interpreter.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Hash)]
pub enum DType {
    Bool,
    I32,
    I64,
    F32,
    F64,
}

impl DType {
    /// The Numpy name of the dtype, used in error messages.
    pub fn name(self) -> &'static str {
        match self {
            DType::Bool => "bool",
            DType::I32 => "int32",
            DType::I64 => "int64",
            DType::F32 => "float32",
            DType::F64 => "float64",
        }
    }
}

impl<'a, 'py> FromPyObject<'a, 'py> for DType {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        // Usually the object is already a Numpy dtype descriptor. If it is not (for example a
        // Python type or a string coming from a primitive parameter), fall back to normalising it
        // with `numpy.dtype(obj)`.
        let descriptor = match obj.cast::<PyArrayDescr>() {
            Ok(descriptor) => descriptor.to_owned(),
            Err(_) => obj
                .py()
                .import("numpy")?
                .getattr("dtype")?
                .call1((obj,))?
                .cast_into::<PyArrayDescr>()?,
        };
        // The kind is a single character code, for example b'b' for booleans, b'i' for signed
        // integers and b'f' for floating point numbers. Together with the item size in bytes it
        // uniquely determines each of the dtypes we support.
        match (descriptor.kind(), descriptor.itemsize()) {
            (b'b', 1) => Ok(DType::Bool),
            (b'i', 4) => Ok(DType::I32),
            (b'i', 8) => Ok(DType::I64),
            (b'f', 4) => Ok(DType::F32),
            (b'f', 8) => Ok(DType::F64),
            _ => Err(PyTypeError::new_err(format!(
                "Dtype `{}` is not supported by the interpreter",
                descriptor.str()?
            ))),
        }
    }
}

/// A dtype-generic array value. Each variant wraps a `CowArray`, so a value is either an unowned
/// view (external values living in the Python interpreter or borrowed from another value) or an
/// owned array (local values the interpreter has calculated itself).
#[derive(Debug)]
pub enum DynValue<'a> {
    Bool(CowArray<'a, bool, IxDyn>),
    I32(CowArray<'a, i32, IxDyn>),
    I64(CowArray<'a, i64, IxDyn>),
    F32(CowArray<'a, f32, IxDyn>),
    F64(CowArray<'a, f64, IxDyn>),
}

impl<'a> DynValue<'a> {
    /// The dtype of the value.
    pub fn dtype(&self) -> DType {
        match self {
            DynValue::Bool(_) => DType::Bool,
            DynValue::I32(_) => DType::I32,
            DynValue::I64(_) => DType::I64,
            DynValue::F32(_) => DType::F32,
            DynValue::F64(_) => DType::F64,
        }
    }

    /// Return the size of each axis.
    pub fn shape(&self) -> &[usize] {
        match self {
            DynValue::Bool(array) => array.shape(),
            DynValue::I32(array) => array.shape(),
            DynValue::I64(array) => array.shape(),
            DynValue::F32(array) => array.shape(),
            DynValue::F64(array) => array.shape(),
        }
    }

    /// Create a new value viewing the data of this one.
    pub fn view(&self) -> DynValue<'_> {
        match self {
            DynValue::Bool(array) => DynValue::Bool(array.view().into()),
            DynValue::I32(array) => DynValue::I32(array.view().into()),
            DynValue::I64(array) => DynValue::I64(array.view().into()),
            DynValue::F32(array) => DynValue::F32(array.view().into()),
            DynValue::F64(array) => DynValue::F64(array.view().into()),
        }
    }

    /// Convert into a value that owns its data, copying the data if it was a view. The result
    /// borrows nothing, so it can be given any lifetime the caller needs. Note that `DynValue` is
    /// invariant over its lifetime parameter (because `CowArray` is), so this generic lifetime is
    /// also the only way to convert between lifetimes.
    pub fn into_owned<'b>(self) -> DynValue<'b> {
        match self {
            DynValue::Bool(array) => DynValue::Bool(array.into_owned().into()),
            DynValue::I32(array) => DynValue::I32(array.into_owned().into()),
            DynValue::I64(array) => DynValue::I64(array.into_owned().into()),
            DynValue::F32(array) => DynValue::F32(array.into_owned().into()),
            DynValue::F64(array) => DynValue::F64(array.into_owned().into()),
        }
    }

    /// Interpret the value as a single boolean scalar. Used to read the predicate of a `while`
    /// loop condition. Errors if the value is not a single-element boolean array.
    pub fn as_scalar_bool(&self) -> PyResult<bool> {
        match self {
            DynValue::Bool(array) => read_single_element(array),
            other => Err(PyTypeError::new_err(format!(
                "Expected a boolean scalar, but got a value of dtype `{}`",
                other.dtype().name()
            ))),
        }
    }

    /// Interpret the value as a single integer scalar. Used to read the branch index of a `cond`.
    /// Errors if the value is not a single-element integer array.
    pub fn as_scalar_index(&self) -> PyResult<i64> {
        match self {
            DynValue::I32(array) => read_single_element(array).map(i64::from),
            DynValue::I64(array) => read_single_element(array),
            other => Err(PyTypeError::new_err(format!(
                "Expected an integer scalar, but got a value of dtype `{}`",
                other.dtype().name()
            ))),
        }
    }

    /// Convert into a Numpy array, copying the data if the value was a view.
    pub fn into_pyarray<'py>(self, py: Python<'py>) -> Bound<'py, PyAny> {
        match self {
            DynValue::Bool(array) => {
                PyArrayDyn::from_owned_array(py, array.into_owned()).into_any()
            }
            DynValue::I32(array) => PyArrayDyn::from_owned_array(py, array.into_owned()).into_any(),
            DynValue::I64(array) => PyArrayDyn::from_owned_array(py, array.into_owned()).into_any(),
            DynValue::F32(array) => PyArrayDyn::from_owned_array(py, array.into_owned()).into_any(),
            DynValue::F64(array) => PyArrayDyn::from_owned_array(py, array.into_owned()).into_any(),
        }
    }
}

/// Evaluate a dtype-generic expression on a floating point value, wrapping the result in the same
/// variant as the input. Any other dtype produces a `TypeError` naming the primitive.
macro_rules! dispatch_unary_float {
    ($primitive_name:expr, $value:expr, |$array:ident| $body:expr) => {
        match $value {
            $crate::dtype::DynValue::F32($array) => {
                Ok($crate::dtype::DynValue::F32(($body).into()))
            }
            $crate::dtype::DynValue::F64($array) => {
                Ok($crate::dtype::DynValue::F64(($body).into()))
            }
            other => Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "Primitive `{}` is not supported for dtype `{}`",
                $primitive_name,
                other.dtype().name()
            ))),
        }
    };
}

/// Read the single element out of a scalar (one-element) array. Errors if the array holds a
/// different number of elements.
fn read_single_element<T>(array: &CowArray<T, IxDyn>) -> PyResult<T>
where
    T: Copy,
{
    let mut elements = array.iter();
    match (elements.next(), elements.next()) {
        (Some(&element), None) => Ok(element),
        _ => Err(PyValueError::new_err(format!(
            "Expected a scalar (single-element) array, but got one of shape {:?}",
            array.shape()
        ))),
    }
}

/// Compute the numpy-style broadcast of two shapes. Dimensions are aligned at the trailing end,
/// and each pair of sizes must be equal or have one side equal to 1, in which case the larger
/// size is taken. A mismatch produces a `ValueError` naming the primitive.
pub fn broadcast_shapes(
    primitive_name: &str,
    lhs_shape: &[usize],
    rhs_shape: &[usize],
) -> PyResult<Vec<usize>> {
    let rank = lhs_shape.len().max(rhs_shape.len());
    let mut result = Vec::with_capacity(rank);
    for offset in 1..=rank {
        let lhs_size = if offset <= lhs_shape.len() {
            lhs_shape[lhs_shape.len() - offset]
        } else {
            1
        };
        let rhs_size = if offset <= rhs_shape.len() {
            rhs_shape[rhs_shape.len() - offset]
        } else {
            1
        };
        let result_size = if lhs_size == rhs_size {
            lhs_size
        } else if lhs_size == 1 {
            rhs_size
        } else if rhs_size == 1 {
            lhs_size
        } else {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Primitive `{}` received operands with incompatible shapes {:?} and {:?}",
                primitive_name, lhs_shape, rhs_shape
            )));
        };
        result.push(result_size);
    }
    result.reverse();
    Ok(result)
}

/// Combine two arrays elementwise into a new owned array, broadcasting them to a common shape
/// first (see `broadcast_shapes`). The element types are `Copy`, so elements are passed to
/// `combine` by value.
pub fn broadcast_zip<A, B, C>(
    primitive_name: &str,
    left: &CowArray<A, IxDyn>,
    right: &CowArray<B, IxDyn>,
    combine: impl Fn(A, B) -> C,
) -> PyResult<ArrayD<C>>
where
    A: Copy,
    B: Copy,
{
    let shape = broadcast_shapes(primitive_name, left.shape(), right.shape())?;
    // Both broadcasts succeed because `shape` was computed to be compatible with both operands.
    let left_view = left
        .broadcast(shape.clone())
        .expect("The shape is broadcastable.");
    let right_view = right.broadcast(shape).expect("The shape is broadcastable.");
    Ok(Zip::from(&left_view)
        .and(&right_view)
        .map_collect(|&lhs_element, &rhs_element| combine(lhs_element, rhs_element)))
}

/// Evaluate a dtype-generic expression on a numeric value, wrapping the result in the same
/// variant as the input. A boolean input produces a `TypeError` naming the primitive.
macro_rules! dispatch_unary_numeric {
    ($primitive_name:expr, $value:expr, |$array:ident| $body:expr) => {
        match $value {
            $crate::dtype::DynValue::I32($array) => {
                Ok($crate::dtype::DynValue::I32(($body).into()))
            }
            $crate::dtype::DynValue::I64($array) => {
                Ok($crate::dtype::DynValue::I64(($body).into()))
            }
            $crate::dtype::DynValue::F32($array) => {
                Ok($crate::dtype::DynValue::F32(($body).into()))
            }
            $crate::dtype::DynValue::F64($array) => {
                Ok($crate::dtype::DynValue::F64(($body).into()))
            }
            other => Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "Primitive `{}` is not supported for dtype `{}`",
                $primitive_name,
                other.dtype().name()
            ))),
        }
    };
}

/// Evaluate a dtype-generic expression on two numeric values of the same dtype, wrapping the
/// result in that same variant. Mismatched or non-numeric dtypes produce a `TypeError` naming the
/// primitive. JAX inserts explicit `convert_element_type` operations during tracing, so operands
/// of a binary primitive in a valid Jaxpr always have equal dtypes and no promotion is needed.
macro_rules! dispatch_binary_numeric {
    ($primitive_name:expr, $lhs_value:expr, $rhs_value:expr, |$left:ident, $right:ident| $body:expr) => {
        match ($lhs_value, $rhs_value) {
            ($crate::dtype::DynValue::I32($left), $crate::dtype::DynValue::I32($right)) => {
                Ok($crate::dtype::DynValue::I32(($body).into()))
            }
            ($crate::dtype::DynValue::I64($left), $crate::dtype::DynValue::I64($right)) => {
                Ok($crate::dtype::DynValue::I64(($body).into()))
            }
            ($crate::dtype::DynValue::F32($left), $crate::dtype::DynValue::F32($right)) => {
                Ok($crate::dtype::DynValue::F32(($body).into()))
            }
            ($crate::dtype::DynValue::F64($left), $crate::dtype::DynValue::F64($right)) => {
                Ok($crate::dtype::DynValue::F64(($body).into()))
            }
            (lhs_other, rhs_other) => Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "Primitive `{}` is not supported for dtypes `{}` and `{}`",
                $primitive_name,
                lhs_other.dtype().name(),
                rhs_other.dtype().name()
            ))),
        }
    };
}

/// Evaluate a comparison on two values of the same dtype, producing a boolean array. The
/// comparison closure receives the two elements by value and returns a `bool`. Every dtype is
/// supported, so this covers comparisons like `eq` and `lt` (booleans compare as `false < true`).
macro_rules! dispatch_binary_compare {
    ($primitive_name:expr, $lhs_value:expr, $rhs_value:expr, |$left:ident, $right:ident| $body:expr) => {
        match ($lhs_value, $rhs_value) {
            ($crate::dtype::DynValue::Bool(left), $crate::dtype::DynValue::Bool(right)) => {
                Ok($crate::dtype::DynValue::Bool(
                    $crate::dtype::broadcast_zip($primitive_name, left, right, |$left, $right| {
                        $body
                    })?
                    .into(),
                ))
            }
            ($crate::dtype::DynValue::I32(left), $crate::dtype::DynValue::I32(right)) => {
                Ok($crate::dtype::DynValue::Bool(
                    $crate::dtype::broadcast_zip($primitive_name, left, right, |$left, $right| {
                        $body
                    })?
                    .into(),
                ))
            }
            ($crate::dtype::DynValue::I64(left), $crate::dtype::DynValue::I64(right)) => {
                Ok($crate::dtype::DynValue::Bool(
                    $crate::dtype::broadcast_zip($primitive_name, left, right, |$left, $right| {
                        $body
                    })?
                    .into(),
                ))
            }
            ($crate::dtype::DynValue::F32(left), $crate::dtype::DynValue::F32(right)) => {
                Ok($crate::dtype::DynValue::Bool(
                    $crate::dtype::broadcast_zip($primitive_name, left, right, |$left, $right| {
                        $body
                    })?
                    .into(),
                ))
            }
            ($crate::dtype::DynValue::F64(left), $crate::dtype::DynValue::F64(right)) => {
                Ok($crate::dtype::DynValue::Bool(
                    $crate::dtype::broadcast_zip($primitive_name, left, right, |$left, $right| {
                        $body
                    })?
                    .into(),
                ))
            }
            (lhs_other, rhs_other) => Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "Primitive `{}` is not supported for dtypes `{}` and `{}`",
                $primitive_name,
                lhs_other.dtype().name(),
                rhs_other.dtype().name()
            ))),
        }
    };
}

/// Evaluate a bitwise or logical operation on two boolean or integer values of the same dtype,
/// wrapping the result in that same variant. This covers `and` and `or`, which are logical on
/// booleans and bitwise on integers, matching JAX. Floating point inputs produce a `TypeError`.
macro_rules! dispatch_binary_bool_int {
    ($primitive_name:expr, $lhs_value:expr, $rhs_value:expr, |$left:ident, $right:ident| $body:expr) => {
        match ($lhs_value, $rhs_value) {
            ($crate::dtype::DynValue::Bool(left), $crate::dtype::DynValue::Bool(right)) => {
                Ok($crate::dtype::DynValue::Bool(
                    $crate::dtype::broadcast_zip($primitive_name, left, right, |$left, $right| {
                        $body
                    })?
                    .into(),
                ))
            }
            ($crate::dtype::DynValue::I32(left), $crate::dtype::DynValue::I32(right)) => {
                Ok($crate::dtype::DynValue::I32(
                    $crate::dtype::broadcast_zip($primitive_name, left, right, |$left, $right| {
                        $body
                    })?
                    .into(),
                ))
            }
            ($crate::dtype::DynValue::I64(left), $crate::dtype::DynValue::I64(right)) => {
                Ok($crate::dtype::DynValue::I64(
                    $crate::dtype::broadcast_zip($primitive_name, left, right, |$left, $right| {
                        $body
                    })?
                    .into(),
                ))
            }
            (lhs_other, rhs_other) => Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "Primitive `{}` is not supported for dtypes `{}` and `{}`",
                $primitive_name,
                lhs_other.dtype().name(),
                rhs_other.dtype().name()
            ))),
        }
    };
}

/// Apply a fallible, dtype-generic transformation to a value, rewrapping the result in the same
/// variant. The body receives the inner array of the matched variant and must produce a
/// `PyResult<ArrayD<_>>` of the same element type. Used for primitives like `broadcast_in_dim`
/// that reshape or rearrange data without regard to the dtype.
macro_rules! dispatch_all {
    ($value:expr, |$array:ident| $body:expr) => {
        match $value {
            $crate::dtype::DynValue::Bool($array) => {
                Ok($crate::dtype::DynValue::Bool(($body)?.into()))
            }
            $crate::dtype::DynValue::I32($array) => {
                Ok($crate::dtype::DynValue::I32(($body)?.into()))
            }
            $crate::dtype::DynValue::I64($array) => {
                Ok($crate::dtype::DynValue::I64(($body)?.into()))
            }
            $crate::dtype::DynValue::F32($array) => {
                Ok($crate::dtype::DynValue::F32(($body)?.into()))
            }
            $crate::dtype::DynValue::F64($array) => {
                Ok($crate::dtype::DynValue::F64(($body)?.into()))
            }
        }
    };
}

pub(crate) use dispatch_all;
pub(crate) use dispatch_binary_bool_int;
pub(crate) use dispatch_binary_compare;
pub(crate) use dispatch_binary_numeric;
pub(crate) use dispatch_unary_float;
pub(crate) use dispatch_unary_numeric;
