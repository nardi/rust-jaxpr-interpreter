use enum_dispatch::enum_dispatch;
use pyo3::{exceptions::PyTypeError, prelude::*};

use super::{Atom, Var};

// These imports are necessary for enum_dispatch to work. TODO: figure out why, it kind of ruins the
// separation of the IR and the interpreter.
use crate::dtype::DynValue;
use crate::interpreter::binary::EvalBinaryJaxprPrimitive;

/// Define a parameterless (marker) binary primitive struct together with the name of the JAX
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

marker_primitive!(AddPrimitive, "add");
marker_primitive!(SubPrimitive, "sub");
marker_primitive!(MulPrimitive, "mul");
marker_primitive!(DivPrimitive, "div");
marker_primitive!(MaxPrimitive, "max");
marker_primitive!(LtPrimitive, "lt");
marker_primitive!(EqPrimitive, "eq");
marker_primitive!(AndPrimitive, "and");
marker_primitive!(OrPrimitive, "or");

#[derive(Debug)]
#[enum_dispatch]
pub enum BinaryJaxprPrimitive {
    Add(AddPrimitive),
    Sub(SubPrimitive),
    Mul(MulPrimitive),
    Div(DivPrimitive),
    Max(MaxPrimitive),
    Lt(LtPrimitive),
    Eq(EqPrimitive),
    And(AndPrimitive),
    Or(OrPrimitive),
}
#[derive(Debug)]
pub struct BinaryJaxprEqn<'py> {
    pub invars: [Atom<'py>; 2],
    pub outvars: [Var; 1],
    pub primitive: BinaryJaxprPrimitive,
}

impl<'a, 'py> FromPyObject<'a, 'py> for BinaryJaxprEqn<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let primitive_name: String = obj.getattr("primitive")?.getattr("name")?.extract()?;
        let _params = obj.getattr("params")?;

        let primitive = match primitive_name.as_str() {
            AddPrimitive::NAME => BinaryJaxprPrimitive::Add(AddPrimitive),
            SubPrimitive::NAME => BinaryJaxprPrimitive::Sub(SubPrimitive),
            MulPrimitive::NAME => BinaryJaxprPrimitive::Mul(MulPrimitive),
            DivPrimitive::NAME => BinaryJaxprPrimitive::Div(DivPrimitive),
            MaxPrimitive::NAME => BinaryJaxprPrimitive::Max(MaxPrimitive),
            LtPrimitive::NAME => BinaryJaxprPrimitive::Lt(LtPrimitive),
            EqPrimitive::NAME => BinaryJaxprPrimitive::Eq(EqPrimitive),
            AndPrimitive::NAME => BinaryJaxprPrimitive::And(AndPrimitive),
            OrPrimitive::NAME => BinaryJaxprPrimitive::Or(OrPrimitive),
            _ => Err(PyTypeError::new_err(format!(
                "Primitive `{primitive_name}` is not a known binary primitive"
            )))?,
        };

        Ok(BinaryJaxprEqn {
            invars: obj.getattr("invars")?.extract()?,
            outvars: obj.getattr("outvars")?.extract()?,
            primitive: primitive,
        })
    }
}
