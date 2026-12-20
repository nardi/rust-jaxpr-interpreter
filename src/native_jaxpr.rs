//! Contains `NativeJaxpr`, the Python class of the extension module `oxijax._native`.
//!
//! The class is in its own module so that the module root only registers it. The class stores a
//! converted Jaxpr, so that each call of `evaluate` only needs to read the arguments.

use std::env;

use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

use crate::interpreter::evaluate_jaxpr;
use crate::jaxpr::ClosedJaxpr;
use crate::parse::{PyDynArray, parse_constants, parse_jaxpr};

/// Print the Jaxpr when the environment variable `OXIJAX_PRINT_JAXPR` is set.
fn print_jaxpr_if_requested(closed_jaxpr: &ClosedJaxpr) {
    if env::var("OXIJAX_PRINT_JAXPR").is_ok() {
        println!("{closed_jaxpr:#?}");
    }
}

/// Evaluate a parsed Jaxpr on NumPy arrays and return the outputs as a list of NumPy arrays.
fn evaluate_to_list<'py>(
    py: Python<'py>,
    closed_jaxpr: &ClosedJaxpr,
    arguments: &[PyDynArray<'py>],
) -> PyResult<Bound<'py, PyList>> {
    let outputs = evaluate_jaxpr(
        closed_jaxpr,
        arguments.iter().map(|array| Ok(array.as_view())),
    )?;
    PyList::new(py, outputs.into_iter().map(|value| value.into_pyarray(py)))
}

/// A Jaxpr with its constants, converted to the Rust representation.
///
/// The conversion copies the constants once, so that each call of `evaluate` only reads the
/// arguments.
#[pyclass(frozen, module = "oxijax._native")]
pub struct NativeJaxpr {
    closed_jaxpr: ClosedJaxpr,
}

#[pymethods]
impl NativeJaxpr {
    /// Convert a JAX `Jaxpr` and its constants.
    #[new]
    fn new(jaxpr: &Bound<'_, PyAny>, consts: &Bound<'_, PyAny>) -> PyResult<Self> {
        let closed_jaxpr = ClosedJaxpr {
            jaxpr: parse_jaxpr(jaxpr)?,
            constants: parse_constants(consts)?,
        };
        print_jaxpr_if_requested(&closed_jaxpr);
        Ok(NativeJaxpr { closed_jaxpr })
    }

    /// Evaluate the Jaxpr on NumPy arrays and return the outputs as NumPy arrays.
    #[pyo3(signature = (*args))]
    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        args: &Bound<'py, PyTuple>,
    ) -> PyResult<Bound<'py, PyList>> {
        let arguments = args
            .iter()
            .map(|argument| argument.extract())
            .collect::<PyResult<Vec<PyDynArray>>>()?;
        evaluate_to_list(py, &self.closed_jaxpr, &arguments)
    }
}

#[cfg(test)]
mod tests {
    //! Tests for `NativeJaxpr`, which use a Jaxpr that is built directly in Rust.

    use super::NativeJaxpr;
    use crate::jaxpr::ClosedJaxpr;
    use crate::jaxpr::{Atom, Jaxpr};
    use pyo3::prelude::{PyAnyMethods, PyListMethods, Python};
    use pyo3::types::PyTuple;

    /// Create a `NativeJaxpr` for a Jaxpr without equations, which returns its constant.
    fn create_constant_jaxpr() -> NativeJaxpr {
        let constant = crate::dtype::DynValue::F32(ndarray::CowArray::from(
            ndarray::ArrayD::from_elem(ndarray::IxDyn(&[]), 3.0f32),
        ));
        let abstract_value = crate::jaxpr::AbstractValue {
            shape: Box::new([]),
            dtype: crate::dtype::DType::F32,
        };
        NativeJaxpr {
            closed_jaxpr: ClosedJaxpr {
                jaxpr: Jaxpr {
                    constant_variables: Box::new([crate::jaxpr::InputVariable {
                        index: 0,
                        abstract_value,
                    }]),
                    argument_variables: Box::new([]),
                    outputs: Box::new([Atom::Variable(0)]),
                    equations: Box::new([]),
                    variable_count: 1,
                },
                constants: Box::new([constant]),
            },
        }
    }

    /// `evaluate` returns the constant of a Jaxpr that has no arguments.
    #[test]
    fn evaluate_returns_the_constant_of_a_jaxpr_without_arguments() {
        Python::initialize();
        Python::attach(|py| {
            let native_jaxpr = create_constant_jaxpr();
            let arguments = PyTuple::empty(py);
            let outputs = native_jaxpr.evaluate(py, &arguments).unwrap();
            assert_eq!(outputs.len(), 1);
            let value: f32 = outputs
                .get_item(0)
                .unwrap()
                .call_method0("item")
                .unwrap()
                .extract()
                .unwrap();
            assert_eq!(value, 3.0);
        });
    }
}
