use ndarray::{CowArray, IxDyn};
use numpy::{PyArrayDescr, PyArrayDescrMethods, PyArrayDyn};
use pyo3::{exceptions::PyTypeError, prelude::*};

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
        let descriptor = obj.cast::<PyArrayDescr>()?;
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
    ($primitive_name:expr, $lhs_value:expr, $rhs_value:expr, |$lhs:ident, $rhs:ident| $body:expr) => {
        match ($lhs_value, $rhs_value) {
            ($crate::dtype::DynValue::I32($lhs), $crate::dtype::DynValue::I32($rhs)) => {
                Ok($crate::dtype::DynValue::I32(($body).into()))
            }
            ($crate::dtype::DynValue::I64($lhs), $crate::dtype::DynValue::I64($rhs)) => {
                Ok($crate::dtype::DynValue::I64(($body).into()))
            }
            ($crate::dtype::DynValue::F32($lhs), $crate::dtype::DynValue::F32($rhs)) => {
                Ok($crate::dtype::DynValue::F32(($body).into()))
            }
            ($crate::dtype::DynValue::F64($lhs), $crate::dtype::DynValue::F64($rhs)) => {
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

pub(crate) use dispatch_binary_numeric;
pub(crate) use dispatch_unary_float;
pub(crate) use dispatch_unary_numeric;
