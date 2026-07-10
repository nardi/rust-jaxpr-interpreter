use pyo3::{exceptions::PyTypeError, prelude::*};

use crate::boxed_slice::BoxedSlice;

use super::{Atom, Var};

/// The `select_n` primitive chooses elementwise between several cases according to a predicate.
/// The first input variable is the predicate and the remaining ones are the cases.
#[derive(Debug)]
pub struct SelectNJaxprEqn<'py> {
    pub invars: BoxedSlice<Atom<'py>>,
    pub outvars: [Var; 1],
}

impl SelectNJaxprEqn<'_> {
    pub const NAME: &'static str = "select_n";
}

impl<'a, 'py> FromPyObject<'a, 'py> for SelectNJaxprEqn<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let primitive_name: String = obj.getattr("primitive")?.getattr("name")?.extract()?;
        if primitive_name != SelectNJaxprEqn::NAME {
            return Err(PyTypeError::new_err(format!(
                "Primitive `{primitive_name}` is not the select_n primitive"
            )));
        }

        Ok(SelectNJaxprEqn {
            invars: obj.getattr("invars")?.extract()?,
            outvars: obj.getattr("outvars")?.extract()?,
        })
    }
}
