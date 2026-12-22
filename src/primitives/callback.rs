//! The primitives that call a Python function: `pure_callback`, `io_callback`, `debug_callback`
//! and `debug_print`.
//!
//! The interpreter holds the GIL while it evaluates a Jaxpr, so a callback can call Python
//! directly. A callback receives its inputs as NumPy arrays. The results of `pure_callback` and
//! `io_callback` must have the shapes and dtypes that the equation declares.

use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyDict, PyTuple},
};

use crate::dtype::DynValue;
use crate::jaxpr::AbstractValue;
use crate::parse::{PyDynArray, parse_abstract_value};

/// A primitive that calls a Python function on its inputs.
#[derive(Debug)]
pub struct Callback {
    /// The JAX name of the primitive, which is used in error messages.
    name: String,
    /// The Python function that receives the inputs as NumPy arrays.
    function: Py<PyAny>,
    /// The shape and dtype of each result that the function must return.
    result_values: Box<[AbstractValue]>,
}

impl Callback {
    /// Create the primitive for the equation with the given name, or return `None` when the name
    /// is not a callback primitive. The `primitive` is the JAX `Primitive` of the equation.
    pub fn parse(
        name: &str,
        primitive: &Bound<'_, PyAny>,
        parameters: &Bound<'_, PyDict>,
    ) -> PyResult<Option<Self>> {
        let (function, result_values) = match name {
            "pure_callback" | "io_callback" => {
                let results = parameters
                    .as_any()
                    .get_item("result_avals")?
                    .try_iter()?
                    .map(|value| parse_abstract_value(&value?))
                    .collect::<PyResult<Box<[AbstractValue]>>>()?;
                (parameters.as_any().get_item("callback")?, results)
            }
            "debug_callback" => (parameters.as_any().get_item("callback")?, Box::default()),
            // The `impl` rule of `debug_print` formats the arguments and prints them.
            "debug_print" => {
                let partial = primitive.py().import("functools")?.getattr("partial")?;
                let function = partial.call((primitive.getattr("impl")?,), Some(parameters))?;
                (function, Box::default())
            }
            _ => return Ok(None),
        };
        Ok(Some(Callback {
            name: name.to_owned(),
            function: function.unbind(),
            result_values,
        }))
    }

    /// Return the number of results that the function returns.
    pub fn output_count(&self) -> usize {
        self.result_values.len()
    }

    /// Call the function on the inputs and return its results.
    pub fn evaluate<'r>(&self, inputs: &[DynValue]) -> PyResult<Vec<DynValue<'r>>> {
        Python::attach(|py| {
            let arrays: Vec<_> = inputs
                .iter()
                .map(|value| value.view().into_owned().into_pyarray(py))
                .collect();
            let arguments = PyTuple::new(py, arrays)?;
            let results = self.function.bind(py).call1(arguments)?;
            if self.result_values.is_empty() {
                return Ok(Vec::new());
            }
            let results = results
                .try_iter()
                .map_err(|_| {
                    self.create_result_error("did not return a sequence of arrays".into())
                })?
                .map(|result| {
                    let array: PyDynArray = result?.extract()?;
                    Ok(array.as_view().into_owned())
                })
                .collect::<PyResult<Vec<DynValue>>>()?;
            self.check_results(&results)?;
            Ok(results)
        })
    }

    /// Check that the results have the declared number of arrays, shapes and dtypes.
    fn check_results(&self, results: &[DynValue]) -> PyResult<()> {
        if results.len() != self.result_values.len() {
            return Err(self.create_result_error(format!(
                "returned {} arrays, but the equation declares {}",
                results.len(),
                self.result_values.len()
            )));
        }
        for (position, (result, expected)) in results.iter().zip(&self.result_values).enumerate() {
            if result.dtype() != expected.dtype || result.shape() != &*expected.shape {
                return Err(self.create_result_error(format!(
                    "returned an array of dtype `{}` and shape {:?} at position {position}, but \
                     the equation declares dtype `{}` and shape {:?}",
                    result.dtype().name(),
                    result.shape(),
                    expected.dtype.name(),
                    expected.shape
                )));
            }
        }
        Ok(())
    }

    /// Create the error for a function that returned results with an unexpected form.
    fn create_result_error(&self, description: String) -> PyErr {
        PyValueError::new_err(format!(
            "The function of the primitive `{}` {description}.",
            self.name
        ))
    }
}

#[cfg(test)]
mod tests {
    //! Tests for the callback primitives.

    use ndarray::arr1;
    use pyo3::ffi::c_str;

    use super::Callback;
    use crate::dtype::DynValue;
    use crate::dtype::{DType, assert_value_eq};
    use crate::jaxpr::AbstractValue;
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::Python;
    use pyo3::types::PyDict;

    /// Create a `Callback` that calls the Python function `source` and declares one `float32`
    /// result with the shape `[2]`.
    fn callback_with_function(py: Python<'_>, source: &std::ffi::CStr) -> Callback {
        Callback {
            name: "pure_callback".to_owned(),
            function: py.eval(source, None, None).unwrap().unbind(),
            result_values: Box::new([AbstractValue {
                shape: Box::new([2]),
                dtype: DType::F32,
            }]),
        }
    }

    /// Create an input with two `float32` elements.
    fn input() -> [DynValue<'static>; 1] {
        [DynValue::F32(arr1(&[1.0f32, 2.0]).into_dyn().into())]
    }

    /// The `Callback` primitive returns the arrays that the function returns.
    #[test]
    fn callback_returns_function_results() {
        Python::initialize();
        Python::attach(|py| {
            let callback = callback_with_function(py, c_str!("lambda array: (array * 2,)"));
            assert_eq!(callback.output_count(), 1);
            let outputs = callback.evaluate(&input()).unwrap();
            assert_value_eq!(outputs[0], F32, arr1(&[2.0f32, 4.0]).into_dyn());
        });
    }

    /// The `Callback` primitive raises a `ValueError` for a result with a wrong shape or dtype.
    #[test]
    fn callback_rejects_wrong_result_form() {
        Python::initialize();
        Python::attach(|py| {
            for source in [
                c_str!("lambda array: (array[:1],)"),
                c_str!("lambda array: (array.astype('int32'),)"),
                c_str!("lambda array: ()"),
            ] {
                let error = callback_with_function(py, source)
                    .evaluate(&input())
                    .unwrap_err();
                assert!(error.is_instance_of::<PyValueError>(py));
            }
        });
    }

    /// The `Callback` primitive raises a `ValueError` for a result that is not a sequence.
    #[test]
    fn callback_rejects_a_result_that_is_not_a_sequence() {
        Python::initialize();
        Python::attach(|py| {
            let error = callback_with_function(py, c_str!("lambda array: 1"))
                .evaluate(&input())
                .unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }

    /// The `Callback` primitive returns the exception that the function raises.
    #[test]
    fn callback_propagates_function_error() {
        Python::initialize();
        Python::attach(|py| {
            let error = callback_with_function(py, c_str!("lambda array: 1 / 0"))
                .evaluate(&input())
                .unwrap_err();
            assert!(error.is_instance_of::<pyo3::exceptions::PyZeroDivisionError>(py));
        });
    }

    /// A callback primitive with no declared results ignores the return value of the function.
    #[test]
    fn callback_without_results_returns_nothing() {
        Python::initialize();
        Python::attach(|py| {
            let mut callback = callback_with_function(py, c_str!("lambda array: None"));
            callback.result_values = Box::default();
            assert!(callback.evaluate(&input()).unwrap().is_empty());
        });
    }

    /// The parser returns `None` for a primitive that is not a callback.
    #[test]
    fn callback_parse_ignores_other_primitives() {
        Python::initialize();
        Python::attach(|py| {
            let parameters = PyDict::new(py);
            assert!(
                Callback::parse("sin", py.None().bind(py), &parameters)
                    .unwrap()
                    .is_none()
            );
        });
    }
}
