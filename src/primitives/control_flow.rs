//! The control flow primitives `while` and `cond`, which evaluate nested Jaxprs.
//!
//! The nested Jaxprs are evaluated with `evaluate_jaxpr`, each with its own environment.

use pyo3::{PyResult, exceptions::PyValueError, prelude::*, types::PyDict};

use crate::dtype::DynValue;
use crate::interpreter::evaluate_jaxpr;
use crate::jaxpr::ClosedJaxpr;
use crate::parse::{parse_closed_jaxpr, parse_closed_jaxpr_parameter, parse_parameter};

/// The `while` primitive, which evaluates a body Jaxpr as long as a condition Jaxpr returns true.
///
/// The inputs are the condition constants, then the body constants, then the initial carry. The
/// condition Jaxpr takes the condition constants and the carry and returns a boolean. The body
/// Jaxpr takes the body constants and the carry and returns the next carry.
#[derive(Debug)]
pub struct While {
    /// The number of inputs that are constants for the condition.
    pub condition_constant_count: usize,
    /// The Jaxpr that returns whether the loop continues.
    pub condition: ClosedJaxpr,
    /// The number of inputs that are constants for the body.
    pub body_constant_count: usize,
    /// The Jaxpr that returns the next carry.
    pub body: ClosedJaxpr,
}

impl While {
    /// Read the nested Jaxprs and the constant counts from the parameters.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        Ok(While {
            condition_constant_count: parse_parameter(parameters, "cond_nconsts")?,
            condition: parse_closed_jaxpr_parameter(parameters, "cond_jaxpr")?,
            body_constant_count: parse_parameter(parameters, "body_nconsts")?,
            body: parse_closed_jaxpr_parameter(parameters, "body_jaxpr")?,
        })
    }

    /// Return the number of outputs, which is the size of the carry.
    pub fn output_count(&self, input_count: usize) -> usize {
        input_count.saturating_sub(self.condition_constant_count + self.body_constant_count)
    }

    /// Run the loop and return the final carry.
    pub fn evaluate<'r>(&self, inputs: &[DynValue]) -> PyResult<Vec<DynValue<'r>>> {
        let carry_start = self.condition_constant_count + self.body_constant_count;
        if inputs.len() < carry_start {
            return Err(PyValueError::new_err(
                "The primitive `while` has fewer inputs than its number of constants.",
            ));
        }
        let condition_constants = &inputs[..self.condition_constant_count];
        let body_constants = &inputs[self.condition_constant_count..carry_start];

        // The first carry is a copy of the inputs, and each iteration replaces it with the owned
        // outputs of the body.
        let mut carry: Vec<DynValue<'r>> = inputs[carry_start..]
            .iter()
            .map(|value| value.view().into_owned())
            .collect();
        loop {
            let condition_outputs = evaluate_jaxpr(
                &self.condition,
                condition_constants
                    .iter()
                    .map(DynValue::view)
                    .chain(carry.iter().map(DynValue::view))
                    .map(Ok),
            )?;
            if !condition_outputs[0].as_scalar_bool()? {
                return Ok(carry);
            }
            carry = evaluate_jaxpr(
                &self.body,
                body_constants
                    .iter()
                    .map(DynValue::view)
                    .chain(carry.iter().map(DynValue::view))
                    .map(Ok),
            )?;
        }
    }
}

/// The `cond` primitive, which evaluates one of several branch Jaxprs.
///
/// The first input is the branch index, and the other inputs are the operands for the branch.
#[derive(Debug)]
pub struct Cond {
    /// The branch Jaxprs, in the order of their index.
    pub branches: Box<[ClosedJaxpr]>,
}

impl Cond {
    /// Read the branch Jaxprs from the `branches` parameter.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        let branches = parameters
            .as_any()
            .get_item("branches")?
            .try_iter()?
            .map(|branch| parse_closed_jaxpr(&branch?))
            .collect::<PyResult<Box<[ClosedJaxpr]>>>()?;
        if branches.is_empty() {
            return Err(PyValueError::new_err(
                "The primitive `cond` has no branches.",
            ));
        }
        Ok(Cond { branches })
    }

    /// Return the number of outputs, which each branch has.
    pub fn output_count(&self) -> usize {
        self.branches[0].jaxpr.outputs.len()
    }

    /// Evaluate the branch that the index selects and return its outputs.
    pub fn evaluate<'r>(&self, inputs: &[DynValue]) -> PyResult<Vec<DynValue<'r>>> {
        let (branch_index, operands) = inputs
            .split_first()
            .ok_or_else(|| PyValueError::new_err("The primitive `cond` has no branch index."))?;

        // An index outside the valid range is clamped, as in XLA.
        let last_branch = self.branches.len() as i64 - 1;
        let branch_index = branch_index.as_scalar_index()?.clamp(0, last_branch) as usize;
        evaluate_jaxpr(
            &self.branches[branch_index],
            operands.iter().map(|value| Ok(value.view())),
        )
    }
}
