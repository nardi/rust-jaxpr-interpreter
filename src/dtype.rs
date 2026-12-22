//! The dtypes that the interpreter supports, and `DynValue`, an array of one of these dtypes.
//!
//! This module also contains the dispatch macros, which apply a dtype-generic expression to the
//! array inside a `DynValue`. The primitive modules use them, so that each primitive states its
//! supported dtypes in one place.

use ndarray::{ArrayD, Axis, CowArray, IxDyn, Zip};
use numpy::{PyArrayDescr, PyArrayDescrMethods, PyArrayDyn};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
};

/// Call the macro `$callback` with the list of supported dtypes.
///
/// Each entry contains the variant name, the Rust element type, the NumPy name, the NumPy kind
/// character and the item size in bytes. Each type that has one variant for each dtype is created
/// from this list, so that a new dtype is added in one place.
macro_rules! with_dtypes {
    ($callback:ident) => {
        $callback! {
            Bool: bool, "bool", b'b', 1;
            I8: i8, "int8", b'i', 1;
            I16: i16, "int16", b'i', 2;
            I32: i32, "int32", b'i', 4;
            I64: i64, "int64", b'i', 8;
            U8: u8, "uint8", b'u', 1;
            U16: u16, "uint16", b'u', 2;
            U32: u32, "uint32", b'u', 4;
            U64: u64, "uint64", b'u', 8;
            F16: half::f16, "float16", b'f', 2;
            BF16: half::bf16, "bfloat16", b'V', 2;
            F32: f32, "float32", b'f', 4;
            F64: f64, "float64", b'f', 8;
            C64: num_complex::Complex<f32>, "complex64", b'c', 8;
            C128: num_complex::Complex<f64>, "complex128", b'c', 16;
        }
    };
}

pub(crate) use with_dtypes;

/// Define `DType`, `DynValue` and the methods that have one match arm for each dtype.
macro_rules! define_dtypes {
    ($($variant:ident: $element:ty, $name:literal, $kind:literal, $size:literal;)*) => {
        /// The element types (dtypes) supported by the interpreter.
        #[derive(Debug, Clone, Copy, Eq, PartialEq, Hash)]
        pub enum DType {
            $($variant,)*
        }

        impl DType {
            /// The NumPy name of the dtype, used in error messages.
            pub fn name(self) -> &'static str {
                match self {
                    $(DType::$variant => $name,)*
                }
            }

            /// The size of one element in bytes.
            pub fn item_size(self) -> usize {
                match self {
                    $(DType::$variant => $size,)*
                }
            }

            /// Whether the dtype is a signed or unsigned integer type.
            pub fn is_integer(self) -> bool {
                match self {
                    $(DType::$variant => $kind == b'i' || $kind == b'u',)*
                }
            }

            /// Whether the dtype is a half-precision floating-point type (`float16` or
            /// `bfloat16`).
            pub fn is_half(self) -> bool {
                matches!(self, DType::F16 | DType::BF16)
            }

            /// Find the dtype for a NumPy kind character and an item size in bytes.
            fn from_kind_and_size(kind: u8, size: usize) -> Option<Self> {
                match (kind, size) {
                    $(($kind, $size) => Some(DType::$variant),)*
                    _ => None,
                }
            }
        }

        /// A dtype-generic array value. Each variant contains a `CowArray`. A value is either a
        /// view or an owned array that the interpreter has computed. A view refers to a NumPy array
        /// or to another value.
        #[derive(Debug)]
        pub enum DynValue<'a> {
            $($variant(CowArray<'a, $element, IxDyn>),)*
        }

        impl<'a> DynValue<'a> {
            /// The dtype of the value.
            pub fn dtype(&self) -> DType {
                match self {
                    $(DynValue::$variant(_) => DType::$variant,)*
                }
            }

            /// Return the size of each axis.
            pub fn shape(&self) -> &[usize] {
                match self {
                    $(DynValue::$variant(array) => array.shape(),)*
                }
            }

            /// Create a new value that is a view of the data in this one.
            pub fn view(&self) -> DynValue<'_> {
                match self {
                    $(DynValue::$variant(array) => DynValue::$variant(array.view().into()),)*
                }
            }

            /// Convert into a value that owns its data, with a copy if the value is a view.
            ///
            /// The result borrows nothing, so it can have any lifetime. `DynValue` is invariant
            /// over its lifetime parameter (because `CowArray` is), so this generic lifetime is
            /// also the only conversion between lifetimes.
            pub fn into_owned<'b>(self) -> DynValue<'b> {
                match self {
                    $(DynValue::$variant(array) => DynValue::$variant(array.into_owned().into()),)*
                }
            }

            /// Return the elements in row-major order, each as a value without axes.
            pub fn split_into_scalars(&self) -> Vec<DynValue<'static>> {
                match self {
                    $(DynValue::$variant(array) => array
                        .iter()
                        .map(|&element| {
                            DynValue::$variant(
                                ndarray::ArrayD::from_elem(ndarray::IxDyn(&[]), element).into(),
                            )
                        })
                        .collect(),)*
                }
            }

            /// Create a value of the given dtype and shape from its elements in row-major order.
            ///
            /// Each element is a value with one element and the dtype of the result. Another
            /// dtype raises `TypeError`, and a number of elements that does not fit the shape
            /// or an element with more than one entry raises `ValueError`.
            pub fn from_scalars<'b>(
                dtype: DType,
                shape: &[usize],
                scalars: &[DynValue],
            ) -> PyResult<DynValue<'b>> {
                let wrong_scalar = || {
                    PyValueError::new_err(format!(
                        "The {} elements do not fit the shape {shape:?}.",
                        scalars.len()
                    ))
                };
                match dtype {
                    $(DType::$variant => {
                        let mut elements = Vec::with_capacity(scalars.len());
                        for scalar in scalars {
                            match scalar {
                                DynValue::$variant(array) if array.len() == 1 => {
                                    elements.extend(array.iter().copied());
                                }
                                DynValue::$variant(_) => return Err(wrong_scalar()),
                                other => {
                                    return Err(PyTypeError::new_err(format!(
                                        "The element has the dtype `{}`, but `{}` is expected.",
                                        other.dtype().name(),
                                        dtype.name()
                                    )));
                                }
                            }
                        }
                        let array = ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(shape), elements)
                            .map_err(|_| wrong_scalar())?;
                        Ok(DynValue::$variant(array.into()))
                    })*
                }
            }

            /// Convert into a NumPy array, with a copy if the value is a view.
            pub fn into_pyarray<'py>(self, py: Python<'py>) -> Bound<'py, PyAny> {
                match self {
                    $(DynValue::$variant(array) => {
                        PyArrayDyn::from_owned_array(py, array.into_owned()).into_any()
                    })*
                }
            }
        }
    };
}

with_dtypes!(define_dtypes);

impl<'a, 'py> FromPyObject<'a, 'py> for DType {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        // Usually the object is already a NumPy dtype descriptor. If it is not (for example a
        // Python type or a string in a primitive parameter), `numpy.dtype(obj)` normalizes it.
        let descriptor = match obj.cast::<PyArrayDescr>() {
            Ok(descriptor) => descriptor.to_owned(),
            Err(_) => obj
                .py()
                .import("numpy")?
                .getattr("dtype")?
                .call1((obj,))?
                .cast_into::<PyArrayDescr>()?,
        };
        // The kind is a single character code, for example b'u' for unsigned integers. Together
        // with the item size in bytes it identifies each supported dtype.
        match DType::from_kind_and_size(descriptor.kind(), descriptor.itemsize()) {
            Some(dtype) => Ok(dtype),
            None => Err(PyTypeError::new_err(format!(
                "Dtype `{}` is not supported by the interpreter.",
                descriptor.str()?
            ))),
        }
    }
}

impl DynValue<'_> {
    /// Create a value in which a half-precision array is widened to `float32`.
    ///
    /// The widening is exact. A value of another dtype becomes a view of the same data.
    pub fn widen_half(&self) -> DynValue<'_> {
        match self {
            DynValue::F16(array) => DynValue::F32(array.mapv(half::f16::to_f32).into()),
            DynValue::BF16(array) => DynValue::F32(array.mapv(half::bf16::to_f32).into()),
            other => other.view(),
        }
    }

    /// Convert a `float32` value to the half-precision dtype `target`, with rounding to the nearest
    /// value. A value of another dtype is returned unchanged, and so is a `float32` value if
    /// `target` is not half-precision.
    pub fn narrow_to_half<'b>(self, target: DType) -> DynValue<'b> {
        match (self, target) {
            (DynValue::F32(array), DType::F16) => {
                DynValue::F16(array.mapv(half::f16::from_f32).into())
            }
            (DynValue::F32(array), DType::BF16) => {
                DynValue::BF16(array.mapv(half::bf16::from_f32).into())
            }
            (other, _) => other.into_owned(),
        }
    }

    /// Read the single element of a boolean scalar, such as the predicate of a `while` loop.
    ///
    /// A value of another dtype raises `TypeError`, and a value with more than one element raises
    /// `ValueError`.
    pub fn as_scalar_bool(&self) -> PyResult<bool> {
        match self {
            DynValue::Bool(array) => read_single_element(array),
            other => Err(PyTypeError::new_err(format!(
                "Expected a boolean scalar, but got a value of dtype `{}`.",
                other.dtype().name()
            ))),
        }
    }

    /// Read the single element of an integer scalar, such as the branch index of a `cond`.
    ///
    /// A value of another dtype raises `TypeError`, and a value with more than one element or a
    /// `uint64` element above the largest `int64` raises `ValueError`.
    pub fn as_scalar_index(&self) -> PyResult<i64> {
        match self {
            DynValue::I8(array) => Ok(read_single_element(array)?.into()),
            DynValue::I16(array) => Ok(read_single_element(array)?.into()),
            DynValue::I32(array) => Ok(read_single_element(array)?.into()),
            DynValue::I64(array) => read_single_element(array),
            DynValue::U8(array) => Ok(read_single_element(array)?.into()),
            DynValue::U16(array) => Ok(read_single_element(array)?.into()),
            DynValue::U32(array) => Ok(read_single_element(array)?.into()),
            DynValue::U64(array) => {
                let element = read_single_element(array)?;
                i64::try_from(element).map_err(|_| {
                    PyValueError::new_err(format!("The index {element} is too large."))
                })
            }
            other => Err(PyTypeError::new_err(format!(
                "Expected an integer scalar, but got a value of dtype `{}`.",
                other.dtype().name()
            ))),
        }
    }
}

/// Define the methods of `DynValue` that take apart or join the first axis, with one match arm for
/// each dtype.
macro_rules! define_first_axis_methods {
    ($($variant:ident: $element:ty, $name:literal, $kind:literal, $size:literal;)*) => {
        impl DynValue<'_> {
            /// Return a view of the part at `index` along the first axis. The value must have at
            /// least one axis, and `index` must be smaller than the size of this axis.
            pub fn index_first_axis(&self, index: usize) -> DynValue<'_> {
                match self {
                    $(DynValue::$variant(array) => {
                        DynValue::$variant(array.index_axis(Axis(0), index).into())
                    })*
                }
            }

            /// Join values of the dtype `dtype` and the shape `element_shape` along a new first
            /// axis. The list can be empty. A value with another dtype or shape raises an error.
            pub fn stack_first_axis<'b>(
                values: &[DynValue],
                dtype: DType,
                element_shape: &[usize],
            ) -> PyResult<DynValue<'b>> {
                match dtype {
                    $(DType::$variant => {
                        let mut views = Vec::with_capacity(values.len());
                        for value in values {
                            match value {
                                DynValue::$variant(array) if array.shape() == element_shape => {
                                    views.push(array.view());
                                }
                                other => {
                                    return Err(PyTypeError::new_err(format!(
                                        "Cannot stack a value of dtype `{}` and shape {:?} \
                                         with the dtype `{}` and shape {element_shape:?}.",
                                        other.dtype().name(),
                                        other.shape(),
                                        $name
                                    )));
                                }
                            }
                        }
                        let stacked = if views.is_empty() {
                            let mut shape = vec![0];
                            shape.extend_from_slice(element_shape);
                            ArrayD::<$element>::from_shape_vec(IxDyn(&shape), Vec::new())
                                .expect("An array with no elements has the shape.")
                        } else {
                            ndarray::stack(Axis(0), &views)
                                .expect("The views have the same shape.")
                        };
                        Ok(DynValue::$variant(stacked.into()))
                    })*
                }
            }
        }
    };
}

with_dtypes!(define_first_axis_methods);

/// Read the single element of a scalar (one-element) array.
///
/// An array with another number of elements raises `ValueError`.
fn read_single_element<T>(array: &CowArray<T, IxDyn>) -> PyResult<T>
where
    T: Copy,
{
    let mut elements = array.iter();
    match (elements.next(), elements.next()) {
        (Some(&element), None) => Ok(element),
        _ => Err(PyValueError::new_err(format!(
            "Expected a scalar (single-element) array, but got one of shape {:?}.",
            array.shape()
        ))),
    }
}

/// Create the `TypeError` for a primitive that does not support the dtype of its operand.
pub fn create_unsupported_dtype_error(primitive_name: &str, value: &DynValue) -> PyErr {
    PyTypeError::new_err(format!(
        "The primitive `{}` is not supported for dtype `{}`.",
        primitive_name,
        value.dtype().name()
    ))
}

/// Create the `TypeError` for a primitive that does not support the dtypes of its two operands.
pub fn create_unsupported_dtypes_error(
    primitive_name: &str,
    left: &DynValue,
    right: &DynValue,
) -> PyErr {
    PyTypeError::new_err(format!(
        "The primitive `{}` is not supported for dtypes `{}` and `{}`.",
        primitive_name,
        left.dtype().name(),
        right.dtype().name()
    ))
}

/// Compute the NumPy broadcast of two shapes.
///
/// The dimensions are aligned at the end, and each pair of sizes must be equal or contain a 1. In
/// the second case the result has the larger size. A mismatch raises `ValueError` with the name of
/// the primitive.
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
            return Err(PyValueError::new_err(format!(
                "Primitive `{}` received operands with incompatible shapes {:?} and {:?}.",
                primitive_name, lhs_shape, rhs_shape
            )));
        };
        result.push(result_size);
    }
    result.reverse();
    Ok(result)
}

/// Combine two arrays elementwise into a new owned array, after a broadcast to a common shape (see
/// `broadcast_shapes`). The element types are `Copy`, so `combine` receives the elements by value.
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
    if let Some(result) = crate::simd::zip_elements(left, right, &combine) {
        return Ok(result);
    }
    let shape = broadcast_shapes(primitive_name, left.shape(), right.shape())?;
    // Both broadcasts succeed because `shape` is compatible with both operands.
    let left_view = left
        .broadcast(shape.clone())
        .expect("The shape is broadcastable.");
    let right_view = right.broadcast(shape).expect("The shape is broadcastable.");
    Ok(Zip::from(&left_view)
        .and(&right_view)
        .map_collect(|&lhs_element, &rhs_element| combine(lhs_element, rhs_element)))
}

/// Apply an expression to each element of a value, and return the result in the same variant.
///
/// Each arm lists a group of variants and the expression for the elements of these variants. The
/// expression is compiled once for each variant, so it can be generic over the element type. A
/// value of a dtype that no arm lists raises `TypeError` with the name of the primitive.
macro_rules! dispatch_elementwise_unary {
    (
        $primitive_name:expr, $value:expr,
        { $([$($variant:ident),+ $(,)?] => |$element:ident| $body:expr),+ $(,)? }
    ) => {
        match $value {
            $($($crate::dtype::DynValue::$variant(array) => Ok($crate::dtype::DynValue::$variant(
                $crate::simd::map_elements(array, |$element| $body).into(),
            )),)+)+
            #[allow(unreachable_patterns)]
            other => Err($crate::dtype::create_unsupported_dtype_error($primitive_name, other)),
        }
    };
}

/// Apply a vectorizable expression to each element of a value of a floating-point dtype. The
/// elements for which a condition holds use a slow scalar expression instead.
///
/// Each arm has the form `[variants] => |element| fast, if condition, else slow`. See
/// `crate::simd::map_elements_with_fallback`.
macro_rules! dispatch_elementwise_unary_with_fallback {
    (
        $primitive_name:expr, $value:expr,
        { $([$($variant:ident),+ $(,)?] =>
            |$element:ident| $fast:expr, if $condition:expr, else $slow:expr),+ $(,)? }
    ) => {
        match $value {
            $($($crate::dtype::DynValue::$variant(array) => Ok($crate::dtype::DynValue::$variant(
                $crate::simd::map_elements_with_fallback(
                    array,
                    |$element| $fast,
                    |$element| $condition,
                    |$element| $slow,
                ).into(),
            )),)+)+
            #[allow(unreachable_patterns)]
            other => Err($crate::dtype::create_unsupported_dtype_error($primitive_name, other)),
        }
    };
}

/// Apply an expression to each element of a value, and return the result in the variant
/// `$output`. The arms are the same as in `dispatch_elementwise_unary`.
macro_rules! dispatch_elementwise_unary_into {
    (
        $primitive_name:expr, $value:expr, $output:ident,
        { $([$($variant:ident),+ $(,)?] => |$element:ident| $body:expr),+ $(,)? }
    ) => {
        match $value {
            $($($crate::dtype::DynValue::$variant(array) => Ok($crate::dtype::DynValue::$output(
                $crate::simd::map_elements(array, |$element| $body).into(),
            )),)+)+
            #[allow(unreachable_patterns)]
            other => Err($crate::dtype::create_unsupported_dtype_error($primitive_name, other)),
        }
    };
}

/// Apply an expression to each pair of broadcast elements of two values of the same dtype, and
/// return the result in that variant.
///
/// The arms are the same as in `dispatch_elementwise_unary`, with two element names. JAX inserts
/// `convert_element_type` equations during tracing, so both operands of a binary primitive in a
/// valid Jaxpr have the same dtype. Other dtype pairs raise `TypeError`.
macro_rules! dispatch_elementwise_binary {
    (
        $primitive_name:expr, $left:expr, $right:expr,
        { $([$($variant:ident),+ $(,)?] => |$left_element:ident, $right_element:ident| $body:expr),+ $(,)? }
    ) => {
        match ($left, $right) {
            $($(
                ($crate::dtype::DynValue::$variant(left), $crate::dtype::DynValue::$variant(right)) => {
                    Ok($crate::dtype::DynValue::$variant(
                        $crate::dtype::broadcast_zip(
                            $primitive_name, left, right, |$left_element, $right_element| $body,
                        )?
                        .into(),
                    ))
                }
            )+)+
            #[allow(unreachable_patterns)]
            (left, right) => Err($crate::dtype::create_unsupported_dtypes_error($primitive_name, left, right)),
        }
    };
}

/// Apply an expression to each pair of broadcast elements of two values of the same dtype, and
/// return the result in the variant `$output`. The arms are the same as in
/// `dispatch_elementwise_binary`.
macro_rules! dispatch_elementwise_binary_into {
    (
        $primitive_name:expr, $left:expr, $right:expr, $output:ident,
        { $([$($variant:ident),+ $(,)?] => |$left_element:ident, $right_element:ident| $body:expr),+ $(,)? }
    ) => {
        match ($left, $right) {
            $($(
                ($crate::dtype::DynValue::$variant(left), $crate::dtype::DynValue::$variant(right)) => {
                    Ok($crate::dtype::DynValue::$output(
                        $crate::dtype::broadcast_zip(
                            $primitive_name, left, right, |$left_element, $right_element| $body,
                        )?
                        .into(),
                    ))
                }
            )+)+
            #[allow(unreachable_patterns)]
            (left, right) => Err($crate::dtype::create_unsupported_dtypes_error($primitive_name, left, right)),
        }
    };
}

/// Apply a fallible, dtype-generic expression to the array in a value of any dtype, and return the
/// result in the same variant.
///
/// The expression receives the array and must return a `PyResult<ArrayD<_>>` with the same element
/// type. Primitives like `broadcast_in_dim` use it, because they move elements without regard to
/// the dtype.
macro_rules! dispatch_all {
    ($value:expr, |$array:ident| $body:expr) => {
        // The match has no fallback arm, so the compiler rejects it if a dtype is missing.
        match $value {
            $crate::dtype::DynValue::Bool($array) => {
                Ok($crate::dtype::DynValue::Bool(($body)?.into()))
            }
            $crate::dtype::DynValue::I8($array) => Ok($crate::dtype::DynValue::I8(($body)?.into())),
            $crate::dtype::DynValue::I16($array) => {
                Ok($crate::dtype::DynValue::I16(($body)?.into()))
            }
            $crate::dtype::DynValue::I32($array) => {
                Ok($crate::dtype::DynValue::I32(($body)?.into()))
            }
            $crate::dtype::DynValue::I64($array) => {
                Ok($crate::dtype::DynValue::I64(($body)?.into()))
            }
            $crate::dtype::DynValue::U8($array) => Ok($crate::dtype::DynValue::U8(($body)?.into())),
            $crate::dtype::DynValue::U16($array) => {
                Ok($crate::dtype::DynValue::U16(($body)?.into()))
            }
            $crate::dtype::DynValue::U32($array) => {
                Ok($crate::dtype::DynValue::U32(($body)?.into()))
            }
            $crate::dtype::DynValue::U64($array) => {
                Ok($crate::dtype::DynValue::U64(($body)?.into()))
            }
            $crate::dtype::DynValue::F16($array) => {
                Ok($crate::dtype::DynValue::F16(($body)?.into()))
            }
            $crate::dtype::DynValue::BF16($array) => {
                Ok($crate::dtype::DynValue::BF16(($body)?.into()))
            }
            $crate::dtype::DynValue::F32($array) => {
                Ok($crate::dtype::DynValue::F32(($body)?.into()))
            }
            $crate::dtype::DynValue::F64($array) => {
                Ok($crate::dtype::DynValue::F64(($body)?.into()))
            }
            $crate::dtype::DynValue::C64($array) => {
                Ok($crate::dtype::DynValue::C64(($body)?.into()))
            }
            $crate::dtype::DynValue::C128($array) => {
                Ok($crate::dtype::DynValue::C128(($body)?.into()))
            }
        }
    };
}

/// Evaluate an expression on the arrays inside a slice of `DynValue`s that all have the same dtype.
/// The result is a `DynValue` of that dtype.
///
/// The body receives a `Vec` of references to the arrays, in the order of the slice. An empty
/// slice raises `ValueError`, and a slice with mixed dtypes raises `TypeError`.
macro_rules! dispatch_all_same_dtype {
    ($values:expr, |$arrays:ident| $body:expr) => {
        $crate::dtype::dispatch_all_same_dtype!(
            @arms $values, $arrays, $body,
            [Bool, I8, I16, I32, I64, U8, U16, U32, U64, F16, BF16, F32, F64, C64, C128]
        )
    };
    (@arms $values:expr, $arrays:ident, $body:expr, [$($variant:ident),+]) => {{
        let values: &[$crate::dtype::DynValue] = $values;
        match values.first() {
            None => Err(::pyo3::exceptions::PyValueError::new_err(
                "The primitive expects at least one operand.",
            )),
            $(Some($crate::dtype::DynValue::$variant(_)) => {
                let mut collected = Vec::with_capacity(values.len());
                let mut mismatch = None;
                for value in values {
                    match value {
                        $crate::dtype::DynValue::$variant(array) => collected.push(array),
                        other => {
                            mismatch = Some(other.dtype().name());
                            break;
                        }
                    }
                }
                match mismatch {
                    Some(other_name) => Err(::pyo3::exceptions::PyTypeError::new_err(format!(
                        "The operands have the different dtypes `{}` and `{}`.",
                        values[0].dtype().name(),
                        other_name
                    ))),
                    None => {
                        let $arrays = collected;
                        ($body).map(|array| {
                            $crate::dtype::DynValue::$variant(array.into())
                        })
                    }
                }
            })+
        }
    }};
}

pub(crate) use dispatch_all_same_dtype;

pub(crate) use dispatch_all;
pub(crate) use dispatch_elementwise_binary;
pub(crate) use dispatch_elementwise_binary_into;
pub(crate) use dispatch_elementwise_unary;
pub(crate) use dispatch_elementwise_unary_into;
pub(crate) use dispatch_elementwise_unary_with_fallback;

/// Assert that a `DynValue` has the dtype named by `$variant` and that its array equals
/// `$expected`. The dtype assertion runs first, so the `if let` always matches.
#[cfg(test)]
macro_rules! assert_value_eq {
    ($value:expr, $variant:ident, $expected:expr) => {
        assert_eq!($value.dtype(), $crate::dtype::DType::$variant);
        if let $crate::dtype::DynValue::$variant(array) = &$value {
            assert_eq!(array, &$expected);
        }
    };
}

#[cfg(test)]
pub(crate) use assert_value_eq;

#[cfg(test)]
mod tests {
    //! Tests for `DType`, `DynValue` and the conversions between dtypes.

    use super::{
        ArrayD, CowArray, DType, DynValue, IntoPyObject, IxDyn, PyAnyMethods, PyTypeError,
        PyValueError, Python, broadcast_shapes, broadcast_zip, create_unsupported_dtype_error,
        create_unsupported_dtypes_error,
    };
    use ndarray::{arr0, array};

    /// The item size of a dtype is the size in bytes of its element type.
    #[test]
    fn item_size_is_the_size_of_the_element_type() {
        assert_eq!(DType::Bool.item_size(), 1);
        assert_eq!(DType::I32.item_size(), size_of::<i32>());
        assert_eq!(DType::F64.item_size(), size_of::<f64>());
    }

    /// The error for an unsupported dtype names the primitive and the dtype.
    #[test]
    fn unsupported_dtype_error_names_the_primitive_and_the_dtype() {
        Python::initialize();
        Python::attach(|py| {
            let value = DynValue::I32(arr0(1).into_dyn().into());
            let error = create_unsupported_dtype_error("sin", &value);
            assert!(error.is_instance_of::<PyTypeError>(py));
            assert_eq!(
                error.value(py).to_string(),
                "The primitive `sin` is not supported for dtype `int32`."
            );
        });
    }

    /// The error for two unsupported dtypes names the primitive and both dtypes.
    #[test]
    fn unsupported_dtypes_error_names_both_dtypes() {
        Python::initialize();
        Python::attach(|py| {
            let left = DynValue::I32(arr0(1).into_dyn().into());
            let right = DynValue::Bool(arr0(true).into_dyn().into());
            let error = create_unsupported_dtypes_error("add", &left, &right);
            assert_eq!(
                error.value(py).to_string(),
                "The primitive `add` is not supported for dtypes `int32` and `bool`."
            );
        });
    }

    /// `broadcast_zip` combines operands of different shapes and rejects incompatible shapes.
    #[test]
    fn broadcast_zip_broadcasts_the_operands() {
        Python::initialize();
        let left: CowArray<f32, IxDyn> = array![[1.0f32], [2.0]].into_dyn().into();
        let right: CowArray<f32, IxDyn> = array![10.0f32, 20.0, 30.0].into_dyn().into();
        let sum = broadcast_zip("add", &left, &right, |a, b| a + b).unwrap();
        assert_eq!(sum.shape(), &[2, 3]);
        assert_eq!(sum[[1, 2]], 32.0);
        let mismatched: CowArray<f32, IxDyn> = array![1.0f32, 2.0].into_dyn().into();
        assert!(broadcast_zip("add", &mismatched, &right, |a, b| a + b).is_err());
    }

    /// The `DType::name` method returns the NumPy name of each dtype.
    #[test]
    fn dtype_name_returns_numpy_names() {
        assert_eq!(DType::Bool.name(), "bool");
        assert_eq!(DType::I32.name(), "int32");
        assert_eq!(DType::I64.name(), "int64");
        assert_eq!(DType::F32.name(), "float32");
        assert_eq!(DType::F64.name(), "float64");
    }

    /// The extraction of a `DType` from a Python type or a name normalizes it with `numpy.dtype`.
    #[test]
    fn dtype_extract_normalizes_python_type_and_name() {
        Python::initialize();
        Python::attach(|py| {
            // A Python type is not a NumPy descriptor, so it is converted with `numpy.dtype`.
            let float_type = py.import("builtins").unwrap().getattr("float").unwrap();
            assert_eq!(float_type.extract::<DType>().unwrap(), DType::F64);
            // A string is normalised the same way.
            let name = "int64".into_pyobject(py).unwrap();
            assert_eq!(name.extract::<DType>().unwrap(), DType::I64);
        });
    }

    /// The extraction of a `DType` from an unsupported dtype raises a `TypeError` that names the
    /// dtype.
    #[test]
    fn dtype_extract_rejects_float128() {
        Python::initialize();
        Python::attach(|py| {
            let name = "float128".into_pyobject(py).unwrap();
            let error = name.extract::<DType>().unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
            assert!(error.to_string().contains("float128"));
        });
    }

    /// The `as_scalar_bool` method reads the element of a single-element boolean value.
    #[test]
    fn as_scalar_bool_reads_single_element() {
        let value = DynValue::Bool(arr0(true).into_dyn().into());
        assert!(value.as_scalar_bool().unwrap());
    }

    /// The `as_scalar_bool` method raises a `TypeError` for a value that is not boolean.
    #[test]
    fn as_scalar_bool_rejects_integer_value() {
        Python::initialize();
        Python::attach(|py| {
            let value = DynValue::I32(arr0(1).into_dyn().into());
            let error = value.as_scalar_bool().unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }

    /// The `as_scalar_bool` method raises a `ValueError` for an array with two elements.
    #[test]
    fn as_scalar_bool_rejects_two_element_array() {
        Python::initialize();
        Python::attach(|py| {
            let value = DynValue::Bool(array![true, false].into_dyn().into());
            let error = value.as_scalar_bool().unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }

    /// The `as_scalar_index` method reads the element of a single-element `int64` value.
    #[test]
    fn as_scalar_index_reads_int64_scalar() {
        let value = DynValue::I64(arr0(7).into_dyn().into());
        assert_eq!(value.as_scalar_index().unwrap(), 7);
    }

    /// The `as_scalar_index` method reads the element of each integer dtype.
    #[test]
    fn as_scalar_index_reads_each_integer_dtype() {
        let values = [
            DynValue::I8(arr0(-3).into_dyn().into()),
            DynValue::I16(arr0(-3).into_dyn().into()),
            DynValue::I32(arr0(-3).into_dyn().into()),
            DynValue::U8(arr0(3).into_dyn().into()),
            DynValue::U16(arr0(3).into_dyn().into()),
            DynValue::U32(arr0(3).into_dyn().into()),
            DynValue::U64(arr0(3).into_dyn().into()),
        ];
        let indices: Vec<i64> = values
            .iter()
            .map(|value| value.as_scalar_index().unwrap())
            .collect();
        assert_eq!(indices, [-3, -3, -3, 3, 3, 3, 3]);
    }

    /// The `as_scalar_index` method raises a `ValueError` for a `uint64` above the largest `int64`.
    #[test]
    fn as_scalar_index_rejects_large_uint64() {
        Python::initialize();
        Python::attach(|py| {
            let value = DynValue::U64(arr0(u64::MAX).into_dyn().into());
            let error = value.as_scalar_index().unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }

    /// The `as_scalar_index` method raises a `TypeError` for a floating point value.
    #[test]
    fn as_scalar_index_rejects_float_value() {
        Python::initialize();
        Python::attach(|py| {
            let value = DynValue::F32(arr0(1.0).into_dyn().into());
            let error = value.as_scalar_index().unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }

    /// The `broadcast_shapes` function aligns the trailing dimensions and takes the larger size.
    #[test]
    fn broadcast_shapes_aligns_trailing_dimensions() {
        assert_eq!(broadcast_shapes("add", &[3], &[2, 3]).unwrap(), vec![2, 3]);
        assert_eq!(broadcast_shapes("add", &[1], &[4]).unwrap(), vec![4]);
    }

    /// The `broadcast_shapes` function raises a `ValueError` for sizes that do not broadcast.
    #[test]
    fn broadcast_shapes_rejects_incompatible_shapes() {
        Python::initialize();
        Python::attach(|py| {
            let error = broadcast_shapes("add", &[2], &[3]).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }

    /// `stack_first_axis` joins values along a new first axis, and an index selects them again, for
    /// each dtype.
    #[test]
    fn stack_first_axis_and_index_first_axis_support_every_dtype() {
        macro_rules! check_all {
            ($($variant:ident: $element:ty, $name:literal, $kind:literal, $size:literal;)*) => {
                $(
                    let pair = || DynValue::$variant(ArrayD::<$element>::default(vec![2]).into());
                    let stacked = DynValue::stack_first_axis(&[pair(), pair()], DType::$variant, &[2])
                        .unwrap();
                    assert_eq!(stacked.shape(), &[2, 2]);
                    assert_eq!(stacked.index_first_axis(1).shape(), &[2]);

                    // A stack of no values is an array with a first axis of length zero.
                    let empty = DynValue::stack_first_axis(&[], DType::$variant, &[3]).unwrap();
                    assert_eq!(empty.shape(), &[0, 3]);

                    // A value with another shape is rejected.
                    let single = DynValue::$variant(ArrayD::<$element>::default(vec![1]).into());
                    assert!(DynValue::stack_first_axis(&[single], DType::$variant, &[2]).is_err());
                )*
            };
        }
        with_dtypes!(check_all);
    }

    /// `stack_first_axis` raises a `TypeError` for a value with another dtype.
    #[test]
    fn stack_first_axis_rejects_a_value_with_another_dtype() {
        Python::initialize();
        Python::attach(|py| {
            let other_dtype = [DynValue::I32(array![1, 2].into_dyn().into())];
            let error = DynValue::stack_first_axis(&other_dtype, DType::F32, &[2]).unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }

    /// The method `scalars` returns the elements in row-major order, and `from_scalars` creates
    /// the value again.
    #[test]
    fn scalars_round_trip() {
        let value = DynValue::I32(array![[1, 2], [3, 4]].into_dyn().into());
        let scalars = value.split_into_scalars();
        assert_eq!(scalars.len(), 4);
        assert!(scalars.iter().all(|scalar| scalar.shape().is_empty()));
        let rebuilt = DynValue::from_scalars(DType::I32, &[2, 2], &scalars).unwrap();
        assert_value_eq!(rebuilt, I32, array![[1, 2], [3, 4]].into_dyn());
    }

    /// The methods `scalars` and `from_scalars` support every dtype and reject elements that do
    /// not fit.
    #[test]
    fn scalars_support_every_dtype() {
        macro_rules! check_all {
            ($($variant:ident: $element:ty, $name:literal, $kind:literal, $size:literal;)*) => {
                $(
                    let pair = DynValue::$variant(ArrayD::<$element>::default(vec![2]).into());
                    let scalars = pair.split_into_scalars();
                    assert_eq!(scalars.len(), 2);
                    let rebuilt = DynValue::from_scalars(DType::$variant, &[1, 2], &scalars)
                        .unwrap();
                    assert_eq!(rebuilt.shape(), &[1, 2]);

                    // A count that does not fit the shape is rejected.
                    assert!(DynValue::from_scalars(DType::$variant, &[3], &scalars).is_err());

                    // An element with another dtype is rejected.
                    let other = if matches!(DType::$variant, DType::I32) {
                        DynValue::F32(ArrayD::<f32>::default(vec![]).into())
                    } else {
                        DynValue::I32(ArrayD::<i32>::default(vec![]).into())
                    };
                    assert!(DynValue::from_scalars(DType::$variant, &[1], &[other]).is_err());

                    // An element with more than one entry is rejected.
                    assert!(DynValue::from_scalars(DType::$variant, &[2], &[pair]).is_err());
                )*
            };
        }
        with_dtypes!(check_all);
    }

    /// The method `from_scalars` raises errors for elements that do not fit.
    #[test]
    fn from_scalars_rejects_elements_that_do_not_fit() {
        Python::initialize();
        Python::attach(|py| {
            let scalars = DynValue::I32(array![1, 2].into_dyn().into()).split_into_scalars();
            let wrong_count = DynValue::from_scalars(DType::I32, &[3], &scalars);
            assert!(wrong_count.unwrap_err().is_instance_of::<PyValueError>(py));
            let wrong_dtype = DynValue::from_scalars(DType::F32, &[2], &scalars);
            assert!(wrong_dtype.unwrap_err().is_instance_of::<PyTypeError>(py));
            let vector = DynValue::I32(array![1, 2].into_dyn().into());
            let not_scalar = DynValue::from_scalars(DType::I32, &[2], &[vector]);
            assert!(not_scalar.unwrap_err().is_instance_of::<PyValueError>(py));
        });
    }
}
