use enum_dispatch::enum_dispatch;
use pyo3::{exceptions::PyTypeError, prelude::*};

use super::{Atom, Var};
use crate::boxed_slice::BoxedSlice;

// These imports are necessary for enum_dispatch to work. TODO: figure out why, it kind of ruins the
// separation of the IR and the interpreter.
use crate::dtype::{DType, DynValue};
use crate::interpreter::unary::EvalUnaryJaxprPrimitive;

#[derive(Debug, FromPyObject, Eq, PartialEq)]
#[pyo3(from_item_all)]
pub struct IntegerPowPrimitive {
    pub y: i32,
}

impl IntegerPowPrimitive {
    pub const NAME: &'static str = "integer_pow";
}

/// The `convert_element_type` primitive casts an array to a new dtype. The other parameters
/// (`weak_type`, `sharding`) do not affect the concrete result and are ignored.
#[derive(Debug)]
pub struct ConvertElementTypePrimitive {
    pub new_dtype: DType,
}

impl ConvertElementTypePrimitive {
    pub const NAME: &'static str = "convert_element_type";
}

/// Define a reduction primitive struct carrying the axes to reduce over, together with the name of
/// the JAX primitive it corresponds to. The axes are extracted from the `axes` parameter.
macro_rules! reduction_primitive {
    ($struct_name:ident, $primitive_name:literal) => {
        #[derive(Debug, FromPyObject)]
        #[pyo3(from_item_all)]
        pub struct $struct_name {
            pub axes: BoxedSlice<usize>,
        }

        impl $struct_name {
            pub const NAME: &'static str = $primitive_name;
        }
    };
}

reduction_primitive!(ReduceSumPrimitive, "reduce_sum");
reduction_primitive!(ReduceMaxPrimitive, "reduce_max");
reduction_primitive!(ReduceAndPrimitive, "reduce_and");

/// The `broadcast_in_dim` primitive reshapes and broadcasts an array to a new shape. Each input
/// axis `i` maps to the output axis named by `broadcast_dimensions[i]`.
#[derive(Debug, FromPyObject)]
#[pyo3(from_item_all)]
pub struct BroadcastInDimPrimitive {
    pub shape: BoxedSlice<usize>,
    pub broadcast_dimensions: BoxedSlice<usize>,
}

impl BroadcastInDimPrimitive {
    pub const NAME: &'static str = "broadcast_in_dim";
}

/// Define a parameterless (marker) unary primitive struct together with the name of the JAX
/// primitive it corresponds to.
macro_rules! marker_primitive {
    ($struct_name:ident, $primitive_name:literal) => {
        #[derive(Debug, Eq, PartialEq)]
        pub struct $struct_name;

        impl $struct_name {
            pub const NAME: &'static str = $primitive_name;
        }
    };
}

marker_primitive!(SinPrimitive, "sin");
marker_primitive!(TanhPrimitive, "tanh");
marker_primitive!(SinhPrimitive, "sinh");
marker_primitive!(ExpPrimitive, "exp");
marker_primitive!(LogPrimitive, "log");
marker_primitive!(SqrtPrimitive, "sqrt");
marker_primitive!(AbsPrimitive, "abs");
marker_primitive!(NegPrimitive, "neg");
marker_primitive!(CopyPrimitive, "copy");
marker_primitive!(NotPrimitive, "not");
marker_primitive!(IsFinitePrimitive, "is_finite");

#[derive(Debug)]
#[enum_dispatch]
pub enum UnaryJaxprPrimitive {
    IntegerPow(IntegerPowPrimitive),
    ConvertElementType(ConvertElementTypePrimitive),
    ReduceSum(ReduceSumPrimitive),
    ReduceMax(ReduceMaxPrimitive),
    ReduceAnd(ReduceAndPrimitive),
    BroadcastInDim(BroadcastInDimPrimitive),
    Sin(SinPrimitive),
    Tanh(TanhPrimitive),
    Sinh(SinhPrimitive),
    Exp(ExpPrimitive),
    Log(LogPrimitive),
    Sqrt(SqrtPrimitive),
    Abs(AbsPrimitive),
    Neg(NegPrimitive),
    Copy(CopyPrimitive),
    Not(NotPrimitive),
    IsFinite(IsFinitePrimitive),
}
#[derive(Debug)]
pub struct UnaryJaxprEqn<'py> {
    pub invars: [Atom<'py>; 1],
    pub outvars: [Var; 1],
    pub primitive: UnaryJaxprPrimitive,
}

impl<'a, 'py> FromPyObject<'a, 'py> for UnaryJaxprEqn<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let primitive_name: String = obj.getattr("primitive")?.getattr("name")?.extract()?;
        let params = obj.getattr("params")?;

        let primitive = match primitive_name.as_str() {
            IntegerPowPrimitive::NAME => UnaryJaxprPrimitive::IntegerPow(params.extract()?),
            ConvertElementTypePrimitive::NAME => {
                let new_dtype = params.get_item("new_dtype")?.extract()?;
                UnaryJaxprPrimitive::ConvertElementType(ConvertElementTypePrimitive { new_dtype })
            }
            ReduceSumPrimitive::NAME => UnaryJaxprPrimitive::ReduceSum(params.extract()?),
            ReduceMaxPrimitive::NAME => UnaryJaxprPrimitive::ReduceMax(params.extract()?),
            ReduceAndPrimitive::NAME => UnaryJaxprPrimitive::ReduceAnd(params.extract()?),
            BroadcastInDimPrimitive::NAME => {
                UnaryJaxprPrimitive::BroadcastInDim(params.extract()?)
            }
            SinPrimitive::NAME => UnaryJaxprPrimitive::Sin(SinPrimitive),
            TanhPrimitive::NAME => UnaryJaxprPrimitive::Tanh(TanhPrimitive),
            SinhPrimitive::NAME => UnaryJaxprPrimitive::Sinh(SinhPrimitive),
            ExpPrimitive::NAME => UnaryJaxprPrimitive::Exp(ExpPrimitive),
            LogPrimitive::NAME => UnaryJaxprPrimitive::Log(LogPrimitive),
            SqrtPrimitive::NAME => UnaryJaxprPrimitive::Sqrt(SqrtPrimitive),
            AbsPrimitive::NAME => UnaryJaxprPrimitive::Abs(AbsPrimitive),
            NegPrimitive::NAME => UnaryJaxprPrimitive::Neg(NegPrimitive),
            CopyPrimitive::NAME => UnaryJaxprPrimitive::Copy(CopyPrimitive),
            NotPrimitive::NAME => UnaryJaxprPrimitive::Not(NotPrimitive),
            IsFinitePrimitive::NAME => UnaryJaxprPrimitive::IsFinite(IsFinitePrimitive),
            _ => Err(PyTypeError::new_err(format!(
                "Primitive `{primitive_name}` is not a known unary primitive"
            )))?,
        };

        Ok(UnaryJaxprEqn {
            invars: obj.getattr("invars")?.extract()?,
            outvars: obj.getattr("outvars")?.extract()?,
            primitive: primitive,
        })
    }
}
