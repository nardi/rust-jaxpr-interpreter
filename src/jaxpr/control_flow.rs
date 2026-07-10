use pyo3::{exceptions::PyTypeError, prelude::*};

use crate::boxed_slice::BoxedSlice;

use super::{Atom, ClosedJaxpr, Var};

/// The `while` primitive repeatedly evaluates a body Jaxpr while a condition Jaxpr returns true.
///
/// The input variables are laid out as the condition constants, followed by the body constants,
/// followed by the initial carry. The condition Jaxpr takes the condition constants and the carry
/// and returns a boolean, and the body Jaxpr takes the body constants and the carry and returns
/// the next carry.
#[derive(Debug)]
pub struct WhileJaxprEqn<'py> {
    pub invars: BoxedSlice<Atom<'py>>,
    pub outvars: BoxedSlice<Var>,
    pub cond_nconsts: usize,
    pub cond_jaxpr: ClosedJaxpr<'py>,
    pub body_nconsts: usize,
    pub body_jaxpr: ClosedJaxpr<'py>,
}

impl WhileJaxprEqn<'_> {
    pub const NAME: &'static str = "while";
}

impl<'a, 'py> FromPyObject<'a, 'py> for WhileJaxprEqn<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let primitive_name: String = obj.getattr("primitive")?.getattr("name")?.extract()?;
        if primitive_name != WhileJaxprEqn::NAME {
            return Err(PyTypeError::new_err(format!(
                "Primitive `{primitive_name}` is not the while primitive"
            )));
        }

        let params = obj.getattr("params")?;
        Ok(WhileJaxprEqn {
            invars: obj.getattr("invars")?.extract()?,
            outvars: obj.getattr("outvars")?.extract()?,
            cond_nconsts: params.get_item("cond_nconsts")?.extract()?,
            cond_jaxpr: params.get_item("cond_jaxpr")?.extract()?,
            body_nconsts: params.get_item("body_nconsts")?.extract()?,
            body_jaxpr: params.get_item("body_jaxpr")?.extract()?,
        })
    }
}

/// The `cond` primitive selects one of several branch Jaxprs based on an integer index and
/// evaluates it. The first input variable is the branch index and the remaining ones are the
/// operands passed to the chosen branch.
#[derive(Debug)]
pub struct CondJaxprEqn<'py> {
    pub invars: BoxedSlice<Atom<'py>>,
    pub outvars: BoxedSlice<Var>,
    pub branches: BoxedSlice<ClosedJaxpr<'py>>,
}

impl CondJaxprEqn<'_> {
    pub const NAME: &'static str = "cond";
}

impl<'a, 'py> FromPyObject<'a, 'py> for CondJaxprEqn<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let primitive_name: String = obj.getattr("primitive")?.getattr("name")?.extract()?;
        if primitive_name != CondJaxprEqn::NAME {
            return Err(PyTypeError::new_err(format!(
                "Primitive `{primitive_name}` is not the cond primitive"
            )));
        }

        let params = obj.getattr("params")?;
        Ok(CondJaxprEqn {
            invars: obj.getattr("invars")?.extract()?,
            outvars: obj.getattr("outvars")?.extract()?,
            branches: params.get_item("branches")?.extract()?,
        })
    }
}
