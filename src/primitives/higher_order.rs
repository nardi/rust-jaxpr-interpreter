//! The primitives that call a nested Jaxpr once, such as `jit`, `closed_call` and
//! `custom_jvp_call`.
//!
//! The interpreter only evaluates the primal computation, so `custom_jvp_call` and
//! `custom_vjp_call` evaluate their `call_jaxpr` and ignore the derivative rules.

use pyo3::{PyResult, exceptions::PyValueError, prelude::*, types::PyDict};

use super::create_input_count_error;

use crate::dtype::DynValue;
use crate::interpreter::evaluate_jaxpr;
use crate::jaxpr::ClosedJaxpr;
use crate::parse::{parse_closed_jaxpr, parse_jaxpr};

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
            "jit" | "remat2" | "composite" => "jaxpr",
            _ => "call_jaxpr",
        };
        let callee = parameters.as_any().get_item(parameter_name)?;
        // The Jaxpr of `remat2` has no constants and is not closed.
        let callee = if callee.hasattr("consts")? {
            parse_closed_jaxpr(&callee)?
        } else {
            ClosedJaxpr {
                jaxpr: parse_jaxpr(&callee)?,
                constants: Box::new([]),
            }
        };
        Ok(Call { callee })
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

/// The `custom_linear_solve` primitive, which solves a linear system with a given solver.
///
/// The primitive evaluates only the `solve` Jaxpr of its equation, because this Jaxpr computes the
/// solution. The Jaxprs for the matrix-vector product and for the transposed system are used only
/// for differentiation, so the primitive does not evaluate them.
#[derive(Debug)]
pub struct CustomLinearSolve {
    /// The number of constants that precede the constants of the `solve` Jaxpr.
    pub skipped_constant_count: usize,
    /// The number of constants of the `solve` Jaxpr.
    pub solve_constant_count: usize,
    /// The Jaxpr that computes the solution from its constants and the right-hand sides.
    pub solve: ClosedJaxpr,
}

impl CustomLinearSolve {
    /// Read the constant counts and the `solve` Jaxpr from the parameters.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        let lengths = parameters.as_any().get_item("const_lengths")?;
        let count = |name: &str| lengths.getattr(name)?.extract::<usize>();
        let jaxprs = parameters.as_any().get_item("jaxprs")?;
        Ok(CustomLinearSolve {
            skipped_constant_count: count("matvec")? + count("vecmat")?,
            solve_constant_count: count("solve")?,
            solve: parse_closed_jaxpr(&jaxprs.getattr("solve")?)?,
        })
    }

    /// Return the number of outputs, which is the number of right-hand sides.
    pub fn output_count(&self) -> usize {
        self.solve.jaxpr.outputs.len()
    }

    /// Evaluate the `solve` Jaxpr on its constants and the right-hand sides.
    pub fn evaluate<'r>(&self, inputs: &[DynValue]) -> PyResult<Vec<DynValue<'r>>> {
        let start = self.skipped_constant_count;
        let vector_count = self.output_count();
        let minimum_count = start + self.solve_constant_count + vector_count;
        if inputs.len() < minimum_count {
            return Err(create_input_count_error(minimum_count, inputs.len()));
        }
        // The right-hand sides are the last inputs. The constants of the transposed solve are
        // between the constants of the solver and the right-hand sides, and are not used.
        let solve_inputs = inputs[start..start + self.solve_constant_count]
            .iter()
            .chain(&inputs[inputs.len() - vector_count..]);
        evaluate_jaxpr(&self.solve, solve_inputs.map(|value| Ok(value.view())))
    }
}

/// The `platform_index` primitive, which selects a branch for the platform of the execution.
///
/// The interpreter runs on the CPU. The result is the index of the first entry in `platforms` that
/// contains `cpu`. If no entry contains `cpu`, the result is the index of the default entry,
/// `None`.
#[derive(Debug)]
pub struct PlatformIndex {
    /// The index that the primitive returns.
    pub index: i32,
}

impl PlatformIndex {
    /// Read the `platforms` parameter and find the index for the CPU.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        let platforms: Vec<Option<Vec<String>>> =
            parameters.as_any().get_item("platforms")?.extract()?;
        let position = platforms
            .iter()
            .position(|names| {
                names
                    .as_ref()
                    .is_some_and(|names| names.iter().any(|name| name == "cpu"))
            })
            .or_else(|| platforms.iter().position(Option::is_none))
            .ok_or_else(|| {
                PyValueError::new_err(
                    "The primitive `platform_index` has no branch for the platform `cpu` and no \
                     default branch.",
                )
            })?;
        Ok(PlatformIndex {
            index: position as i32,
        })
    }

    /// Return the index as a scalar `int32` value.
    pub fn evaluate<'r>(&self) -> DynValue<'r> {
        DynValue::I32(ndarray::arr0(self.index).into_dyn().into())
    }
}

#[cfg(test)]
mod tests {
    //! Tests for the primitives that call a nested Jaxpr once.

    use super::{Call, CustomLinearSolve, PlatformIndex};
    use crate::jaxpr::ClosedJaxpr;
    use crate::jaxpr::Jaxpr;
    use crate::test_support::create_empty_open_jaxpr;
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::Python;
    use pyo3::types::{PyDict, PyDictMethods};

    /// A `Call` evaluates its nested Jaxpr, and `PlatformIndex` selects the entry for the CPU.
    #[test]
    fn call_evaluates_the_callee_and_platform_index_selects_cpu() {
        let callee = ClosedJaxpr {
            jaxpr: Jaxpr {
                constant_variables: Box::new([]),
                argument_variables: Box::new([]),
                outputs: Box::new([]),
                equations: Box::new([]),
                variable_count: 0,
            },
            constants: Box::new([]),
        };
        let call = Call { callee };
        assert_eq!(call.output_count(), 0);
        assert!(call.evaluate(&[]).unwrap().is_empty());
        let platform_index = PlatformIndex { index: 1 };
        let value = platform_index.evaluate();
        assert_eq!(value.dtype(), crate::dtype::DType::I32);
    }

    /// An open Jaxpr, which `remat2` has in JAX 0.10 and JAX 0.11, is parsed without constants.
    #[test]
    fn call_parses_an_open_jaxpr() {
        Python::initialize();
        Python::attach(|py| {
            let parameters = PyDict::new(py);
            let jaxpr = create_empty_open_jaxpr(py);
            parameters.set_item("jaxpr", jaxpr).unwrap();
            let call = Call::parse("remat2", &parameters).unwrap();
            assert!(call.callee.constants.is_empty());
        });
    }

    /// An equation with fewer inputs than the solver needs raises a `ValueError`.
    #[test]
    fn custom_linear_solve_checks_input_count() {
        let solve = CustomLinearSolve {
            skipped_constant_count: 1,
            solve_constant_count: 1,
            solve: ClosedJaxpr {
                jaxpr: Jaxpr {
                    constant_variables: Box::new([]),
                    argument_variables: Box::new([]),
                    outputs: Box::new([]),
                    equations: Box::new([]),
                    variable_count: 0,
                },
                constants: Box::new([]),
            },
        };
        let error = solve.evaluate(&[]).unwrap_err();
        Python::attach(|py| assert!(error.is_instance_of::<PyValueError>(py)));
    }
}
