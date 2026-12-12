//! The primitives that call a nested Jaxpr once, such as `jit` and `custom_jvp_call`.
//!
//! The interpreter only evaluates the primal computation, so `custom_jvp_call` evaluates its
//! `call_jaxpr` and ignores the JVP rule.

use pyo3::{PyResult, prelude::*, types::PyDict};

use crate::dtype::DynValue;
use crate::interpreter::evaluate_jaxpr;
use crate::jaxpr::ClosedJaxpr;
use crate::parse::parse_closed_jaxpr_parameter;

/// A primitive that evaluates a nested Jaxpr on its inputs.
#[derive(Debug)]
pub struct Call {
    /// The Jaxpr that the primitive evaluates.
    pub callee: ClosedJaxpr,
}

impl Call {
    /// Read the nested Jaxpr from the parameter that contains it for the primitive `name`.
    pub fn parse(name: &str, parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        let parameter_name = match name {
            "jit" => "jaxpr",
            _ => "call_jaxpr",
        };
        Ok(Call {
            callee: parse_closed_jaxpr_parameter(parameters, parameter_name)?,
        })
    }

    /// Return the number of outputs of the nested Jaxpr.
    pub fn output_count(&self) -> usize {
        self.callee.jaxpr.outputs.len()
    }

    /// Evaluate the nested Jaxpr and return its outputs.
    pub fn evaluate<'r>(&self, inputs: &[DynValue]) -> PyResult<Vec<DynValue<'r>>> {
        evaluate_jaxpr(&self.callee, inputs.iter().map(|value| Ok(value.view())))
    }
}
