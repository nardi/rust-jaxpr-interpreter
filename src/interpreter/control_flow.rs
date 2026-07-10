use pyo3::{PyErr, exceptions::PyValueError};

use crate::jaxpr::control_flow::{CondJaxprEqn, WhileJaxprEqn};

use super::{EvalJaxprEqn, Interpreter};

impl<'py> EvalJaxprEqn<'py> for WhileJaxprEqn<'py> {
    fn eval_eqn(&'py self, interpreter: &mut Interpreter<'py>) -> Result<(), PyErr> {
        // The inputs are the condition constants, then the body constants, then the initial
        // carry. We copy them into owned values so that the loop does not hold onto a borrow of
        // the interpreter environment, which we need to write into at the end.
        let mut owned_inputs = interpreter.read_or_resolve_owned(&self.invars)?.into_vec();

        let outputs = {
            let body_consts_start = self.cond_nconsts;
            let carry_start = self.cond_nconsts + self.body_nconsts;
            if owned_inputs.len() < carry_start {
                return Err(PyValueError::new_err(
                    "while received fewer inputs than the declared number of constants",
                ));
            }

            // Move the initial carry out of the inputs, leaving the condition and body constants
            // behind. The carry is replaced by the body outputs on each iteration.
            let mut carry = owned_inputs.split_off(carry_start);
            let cond_consts = &owned_inputs[..body_consts_start];
            let body_consts = &owned_inputs[body_consts_start..];

            loop {
                let condition_outputs = Interpreter::eval_jaxpr(
                    &self.cond_jaxpr.jaxpr,
                    self.cond_jaxpr.consts.iter().map(|value| Ok(value.as_view())),
                    cond_consts
                        .iter()
                        .chain(carry.iter())
                        .map(|value| Ok(value.view())),
                )?;
                if !condition_outputs[0].as_scalar_bool()? {
                    break;
                }

                let body_outputs = Interpreter::eval_jaxpr(
                    &self.body_jaxpr.jaxpr,
                    self.body_jaxpr.consts.iter().map(|value| Ok(value.as_view())),
                    body_consts
                        .iter()
                        .chain(carry.iter())
                        .map(|value| Ok(value.view())),
                )?;
                carry = body_outputs.into_vec();
            }

            carry
        };
        interpreter.write(&self.outvars, outputs.into_iter().map(Ok))?;
        Ok(())
    }
}

impl<'py> EvalJaxprEqn<'py> for CondJaxprEqn<'py> {
    fn eval_eqn(&'py self, interpreter: &mut Interpreter<'py>) -> Result<(), PyErr> {
        // Copy the inputs into owned values so that evaluating the branch does not hold onto a
        // borrow of the interpreter environment, which we need to write into at the end.
        let owned_inputs = interpreter.read_or_resolve_owned(&self.invars)?.into_vec();

        let outputs = {
            let (branch_index_value, operands) = owned_inputs
                .split_first()
                .ok_or_else(|| PyValueError::new_err("cond received no branch index"))?;

            // The branch index is clamped into the valid range, matching XLA semantics.
            let branch_index = branch_index_value.as_scalar_index()?;
            let last_branch = self.branches.len() as i64 - 1;
            let branch_index = branch_index.clamp(0, last_branch) as usize;
            let branch = &self.branches[branch_index];

            Interpreter::eval_jaxpr(
                &branch.jaxpr,
                branch.consts.iter().map(|value| Ok(value.as_view())),
                operands.iter().map(|value| Ok(value.view())),
            )?
        };
        interpreter.write(&self.outvars, outputs.into_iter().map(Ok))?;
        Ok(())
    }
}
