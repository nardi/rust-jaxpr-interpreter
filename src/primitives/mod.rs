//! The primitives that the interpreter supports, with one submodule for each family.
//!
//! Each submodule contains the parameter parsing and the evaluation for its primitives. This module
//! contains the `Primitive` enum over all families and `parse_primitive`, which maps a JAX
//! primitive name to a variant. If a primitive is not in this mapping, the parser traces its `impl`
//! rule to another Jaxpr, or compiles the primitive with XLA. If both fail, the parser raises
//! `NotImplementedError` before any evaluation.

mod binary;
mod control_flow;
mod conversion;
mod higher_order;
mod reduction;
mod selection;
mod shape;
mod unary;

use pyo3::{
    exceptions::{PyNotImplementedError, PyValueError},
    prelude::*,
    types::PyDict,
};

use crate::dtype::DynValue;

pub use binary::BinaryOperation;
pub use control_flow::{Cond, While};
pub use conversion::ConvertElementType;
pub use higher_order::Call;
pub use reduction::Reduction;
pub use selection::SelectN;
pub use shape::BroadcastInDim;
pub use unary::UnaryOperation;

/// A primitive with its parameters.
#[derive(Debug)]
pub enum Primitive {
    Unary(UnaryOperation),
    Binary(BinaryOperation),
    ConvertElementType(ConvertElementType),
    Reduction(Reduction),
    BroadcastInDim(BroadcastInDim),
    SelectN(SelectN),
    While(While),
    Cond(Cond),
    Call(Call),
}

/// Map a JAX primitive name and its parameters to a `Primitive`.
pub fn parse_primitive(name: &str, parameters: &Bound<'_, PyDict>) -> PyResult<Primitive> {
    if let Some(operation) = UnaryOperation::parse(name, parameters)? {
        return Ok(Primitive::Unary(operation));
    }
    if let Some(operation) = BinaryOperation::parse(name) {
        return Ok(Primitive::Binary(operation));
    }
    if let Some(reduction) = Reduction::parse(name, parameters)? {
        return Ok(Primitive::Reduction(reduction));
    }
    match name {
        "convert_element_type" => Ok(Primitive::ConvertElementType(ConvertElementType::parse(
            parameters,
        )?)),
        "broadcast_in_dim" => Ok(Primitive::BroadcastInDim(BroadcastInDim::parse(
            parameters,
        )?)),
        "select_n" => Ok(Primitive::SelectN(SelectN)),
        "while" => Ok(Primitive::While(While::parse(parameters)?)),
        "cond" => Ok(Primitive::Cond(Cond::parse(parameters)?)),
        "jit" | "custom_jvp_call" => Ok(Primitive::Call(Call::parse(name, parameters)?)),
        _ => Err(PyNotImplementedError::new_err(format!(
            "The primitive `{name}` is not supported by oxijax."
        ))),
    }
}

impl Primitive {
    /// Return the number of outputs for an equation with `input_count` inputs.
    pub fn output_count(&self, input_count: usize) -> usize {
        match self {
            Primitive::Unary(_)
            | Primitive::Binary(_)
            | Primitive::ConvertElementType(_)
            | Primitive::Reduction(_)
            | Primitive::BroadcastInDim(_)
            | Primitive::SelectN(_) => 1,
            Primitive::While(while_loop) => while_loop.output_count(input_count),
            Primitive::Cond(cond) => cond.output_count(),
            Primitive::Call(call) => call.output_count(),
        }
    }

    /// Evaluate the primitive on the input values and return the owned output values.
    ///
    /// The output lifetime is generic because the outputs own their data, and `DynValue` is
    /// invariant over its lifetime parameter.
    pub fn evaluate<'r>(&self, inputs: &[DynValue]) -> PyResult<Vec<DynValue<'r>>> {
        match self {
            Primitive::Unary(operation) => {
                Ok(vec![operation.evaluate(read_single_input(inputs)?)?])
            }
            Primitive::Binary(operation) => {
                let [left, right] = inputs else {
                    return Err(create_input_count_error(2, inputs.len()));
                };
                Ok(vec![operation.evaluate(left, right)?])
            }
            Primitive::ConvertElementType(conversion) => {
                Ok(vec![conversion.evaluate(read_single_input(inputs)?)])
            }
            Primitive::Reduction(reduction) => {
                Ok(vec![reduction.evaluate(read_single_input(inputs)?)?])
            }
            Primitive::BroadcastInDim(broadcast) => {
                Ok(vec![broadcast.evaluate(read_single_input(inputs)?)?])
            }
            Primitive::SelectN(select) => Ok(vec![select.evaluate(inputs)?]),
            Primitive::While(while_loop) => while_loop.evaluate(inputs),
            Primitive::Cond(cond) => cond.evaluate(inputs),
            Primitive::Call(call) => call.evaluate(inputs),
        }
    }
}

/// Return the only input value of a primitive with one operand.
fn read_single_input<'v, 'a>(inputs: &'v [DynValue<'a>]) -> PyResult<&'v DynValue<'a>> {
    match inputs {
        [value] => Ok(value),
        _ => Err(create_input_count_error(1, inputs.len())),
    }
}

/// Create the error for an equation with the wrong number of inputs.
fn create_input_count_error(expected_count: usize, actual_count: usize) -> PyErr {
    PyValueError::new_err(format!(
        "The primitive expects {expected_count} inputs, but the equation has {actual_count}."
    ))
}
