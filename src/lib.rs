//! The native extension module `oxijax._native`, which evaluates Jaxprs in Rust.
//!
//! The crate converts a Jaxpr to its own representation in `parse`, and evaluates it with the
//! interpreter in `interpreter`. The primitives are in `primitives`, with one module for each
//! family. This module only contains the Python interface.

mod dtype;
mod interpreter;
mod jaxpr;
mod parse;
mod primitives;

use pyo3::prelude::*;

#[pymodule]
mod _native {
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
    struct NativeJaxpr {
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

    /// Evaluate a JAX `Jaxpr` with the signature of `jax.core.eval_jaxpr`.
    #[pyfunction]
    #[pyo3(signature = (jaxpr, consts, *args))]
    fn eval_jaxpr<'py>(
        py: Python<'py>,
        jaxpr: &Bound<'py, PyAny>,
        consts: &Bound<'py, PyAny>,
        args: Vec<PyDynArray<'py>>,
    ) -> PyResult<Bound<'py, PyList>> {
        let closed_jaxpr = ClosedJaxpr {
            jaxpr: parse_jaxpr(jaxpr)?,
            constants: parse_constants(consts)?,
        };
        print_jaxpr_if_requested(&closed_jaxpr);
        evaluate_to_list(py, &closed_jaxpr, &args)
    }
}
