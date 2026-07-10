use pyo3::prelude::*;

mod boxed_slice;
mod dtype;
mod interpreter;
mod jaxpr;

#[pymodule]
mod rust_jaxpr_interpreter {
    use std::env;

    use super::interpreter::Interpreter;
    use super::jaxpr::{Jaxpr, PyDynArray};
    use pyo3::prelude::*;
    use pyo3::types::PyList;

    #[pyfunction]
    fn parse_jaxpr<'py>(jaxpr: Jaxpr<'py>) -> String {
        format!("{:#?}", jaxpr)
    }

    #[pyfunction]
    #[pyo3(signature = (jaxpr, consts, *args))]
    fn eval_jaxpr<'py>(
        py: Python<'py>,
        jaxpr: Jaxpr<'py>,
        consts: Vec<PyDynArray<'py>>,
        args: Vec<PyDynArray<'py>>,
    ) -> PyResult<Bound<'py, PyList>> {
        if env::var("RJI_PRINT_JAXPR").is_ok() {
            // Print the input arguments to check they are correct.
            println!("jaxpr: {:#?}", jaxpr);
            println!("consts: {:?}", consts);
            println!("args: {:?}", args);
        }

        // Convert the input arguments to array views and evaluate the Jaxpr.
        let output_values = Interpreter::eval_jaxpr(
            &jaxpr,
            consts.iter().map(|array| Ok(array.as_view())),
            args.iter().map(|array| Ok(array.as_view())),
        )?;

        // Convert the outputs to a list of Numpy arrays to match the `eval_jaxpr` API.
        PyList::new(
            py,
            output_values.into_iter().map(|value| value.into_pyarray(py)),
        )
    }
}
