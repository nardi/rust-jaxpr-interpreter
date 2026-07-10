use enum_dispatch::enum_dispatch;
use numpy::PyArrayLikeDyn;
use pyo3::{exceptions::PyTypeError, prelude::*, types::PyDict};

use crate::boxed_slice::BoxedSlice;
use crate::dtype::{DType, DynValue};

// These imports are necessary for enum_dispatch to work. TODO: figure out why, it kind of ruins the
// separation of the IR and the interpreter.
use crate::interpreter::{EvalJaxprEqn, Interpreter};

#[derive(Debug, FromPyObject)]
pub struct ShapedArray {
    // The shape is currently only used for debug output, but it will be needed once the
    // interpreter checks shapes or implements shape-manipulating primitives.
    #[allow(dead_code)]
    pub shape: BoxedSlice<usize>,
    pub dtype: DType,
}

#[derive(Debug, FromPyObject)]
pub enum AbstractValue {
    ShapedArray(ShapedArray),
}

impl AbstractValue {
    /// The dtype of the abstract value.
    pub fn dtype(&self) -> DType {
        match self {
            AbstractValue::ShapedArray(shaped_array) => shaped_array.dtype,
        }
    }
}

#[derive(Debug, FromPyObject)]
pub struct Var {
    pub count: isize,
    pub aval: AbstractValue,
}

/// A dtype-generic array living in the Python interpreter. Each variant wraps a `PyArrayLikeDyn`
/// whose element type must match the actual dtype of the Numpy array, so no conversion or copy
/// takes place during extraction. The variant is chosen based on the dtype of the array.
#[derive(Debug)]
pub enum PyDynArray<'py> {
    Bool(PyArrayLikeDyn<'py, bool>),
    I32(PyArrayLikeDyn<'py, i32>),
    I64(PyArrayLikeDyn<'py, i64>),
    F32(PyArrayLikeDyn<'py, f32>),
    F64(PyArrayLikeDyn<'py, f64>),
}

impl<'py> PyDynArray<'py> {
    /// The dtype of the array.
    pub fn dtype(&self) -> DType {
        match self {
            PyDynArray::Bool(_) => DType::Bool,
            PyDynArray::I32(_) => DType::I32,
            PyDynArray::I64(_) => DType::I64,
            PyDynArray::F32(_) => DType::F32,
            PyDynArray::F64(_) => DType::F64,
        }
    }

    /// Create a dtype-generic view of the underlying Numpy array, without copying.
    pub fn as_view(&self) -> DynValue<'_> {
        match self {
            PyDynArray::Bool(array) => DynValue::Bool(array.as_array().into()),
            PyDynArray::I32(array) => DynValue::I32(array.as_array().into()),
            PyDynArray::I64(array) => DynValue::I64(array.as_array().into()),
            PyDynArray::F32(array) => DynValue::F32(array.as_array().into()),
            PyDynArray::F64(array) => DynValue::F64(array.as_array().into()),
        }
    }
}

impl<'a, 'py> FromPyObject<'a, 'py> for PyDynArray<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        // JAX represents literals with a few custom scalar and array types. Some (like
        // TypedNdArray) act as empty iterators and must be converted with their __array__ method,
        // while others (like TypedInt) have no __array__ method at all. We normalise both cases to
        // a proper Numpy array, preserving the object's own dtype so that weakly typed literals do
        // not get promoted to the platform default dtype.
        let array_obj = match obj.getattr("__array__") {
            Ok(array_method) => array_method.call0()?,
            Err(_) => {
                let numpy = obj.py().import("numpy")?;
                let dtype = obj.getattr("dtype")?;
                numpy.getattr("asarray")?.call1((obj, dtype))?
            }
        };

        // Choose the variant to extract based on the actual dtype of the array.
        let dtype: DType = array_obj.getattr("dtype")?.extract()?;
        match dtype {
            DType::Bool => Ok(PyDynArray::Bool(array_obj.extract()?)),
            DType::I32 => Ok(PyDynArray::I32(array_obj.extract()?)),
            DType::I64 => Ok(PyDynArray::I64(array_obj.extract()?)),
            DType::F32 => Ok(PyDynArray::F32(array_obj.extract()?)),
            DType::F64 => Ok(PyDynArray::F64(array_obj.extract()?)),
        }
    }
}

#[derive(Debug)]
pub struct Literal<'py> {
    pub val: PyDynArray<'py>,
    // The abstract value is checked against the value during extraction, and is otherwise only
    // used for debug output right now.
    #[allow(dead_code)]
    pub aval: AbstractValue,
}

impl<'a, 'py> FromPyObject<'a, 'py> for Literal<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let val: PyDynArray = obj.getattr("val")?.extract()?;
        let aval: AbstractValue = obj.getattr("aval")?.extract()?;

        // Defensive check: in a valid Jaxpr the literal value always matches its abstract value.
        if val.dtype() != aval.dtype() {
            return Err(PyTypeError::new_err(format!(
                "Literal has dtype `{}` but its abstract value specifies dtype `{}`",
                val.dtype().name(),
                aval.dtype().name()
            )));
        }

        Ok(Literal { val, aval })
    }
}

#[derive(Debug, FromPyObject)]
pub enum Atom<'py> {
    Var(Var),
    Literal(Literal<'py>),
}

#[derive(Debug, FromPyObject)]
pub struct UnknownPrimitive {
    pub name: String,
}
#[allow(dead_code)]
#[derive(Debug, FromPyObject)]
pub struct UnknownEqn<'py> {
    pub invars: BoxedSlice<Atom<'py>>,
    pub outvars: BoxedSlice<Var>,
    pub primitive: UnknownPrimitive,
    pub params: Bound<'py, PyDict>,
}

pub mod binary;
pub mod control_flow;
pub mod higher_order;
pub mod select_n;
pub mod unary;

use binary::BinaryJaxprEqn;
use control_flow::{CondJaxprEqn, WhileJaxprEqn};
use higher_order::HigherOrderJaxprEqn;
use select_n::SelectNJaxprEqn;
use unary::UnaryJaxprEqn;

#[derive(Debug, FromPyObject)]
#[enum_dispatch]
pub enum JaxprEqn<'py> {
    Unary(UnaryJaxprEqn<'py>),
    Binary(BinaryJaxprEqn<'py>),
    SelectN(SelectNJaxprEqn<'py>),
    While(WhileJaxprEqn<'py>),
    Cond(CondJaxprEqn<'py>),
    HigherOrder(HigherOrderJaxprEqn<'py>),
    Unknown(UnknownEqn<'py>),
}

#[allow(dead_code)]
#[derive(Debug, FromPyObject)]
pub struct Jaxpr<'py> {
    pub constvars: BoxedSlice<Var>,
    pub invars: BoxedSlice<Var>,
    pub outvars: BoxedSlice<Atom<'py>>,
    pub eqns: BoxedSlice<JaxprEqn<'py>>,
}

#[derive(Debug, FromPyObject)]
pub struct ClosedJaxpr<'py> {
    pub jaxpr: Jaxpr<'py>,
    pub consts: BoxedSlice<PyDynArray<'py>>,
}
