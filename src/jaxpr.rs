//! The Rust representation of a Jaxpr, which the interpreter evaluates.
//!
//! The types in this module own all their data and contain no references to Python objects. A
//! parsed Jaxpr can therefore be stored and evaluated many times, also without the GIL. The
//! conversion from the Python objects is in `parse`, and the evaluation is in `interpreter`.

use crate::dtype::{DType, DynValue};
use crate::primitives::Primitive;

/// The index of a variable in the environment of the interpreter.
///
/// Each Jaxpr numbers its variables from zero, in the order of their first appearance. A nested
/// Jaxpr is evaluated with its own environment, so it has its own numbering.
pub type VariableIndex = usize;

/// The shape and dtype that a Jaxpr declares for a variable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AbstractValue {
    /// The size of each axis.
    pub shape: Box<[usize]>,
    /// The element type.
    pub dtype: DType,
}

/// A variable that receives a value from outside the Jaxpr: a constant or an argument.
#[derive(Debug)]
pub struct InputVariable {
    /// The slot that contains the value.
    pub index: VariableIndex,
    /// The declared shape and dtype, which the interpreter checks against the value.
    pub abstract_value: AbstractValue,
}

/// An input or output of an equation: a variable or a literal value.
#[derive(Debug)]
pub enum Atom {
    Variable(VariableIndex),
    Literal(DynValue<'static>),
}

/// One equation in a Jaxpr: a primitive applied to inputs, which writes its outputs to variables.
#[derive(Debug)]
pub struct Equation {
    pub inputs: Box<[Atom]>,
    pub outputs: Box<[VariableIndex]>,
    pub primitive: Primitive,
}

/// A Jaxpr without its constant values.
#[derive(Debug)]
pub struct Jaxpr {
    pub constant_variables: Box<[InputVariable]>,
    pub argument_variables: Box<[InputVariable]>,
    pub outputs: Box<[Atom]>,
    pub equations: Box<[Equation]>,
    /// The number of variable slots that the environment needs.
    pub variable_count: usize,
}

/// A Jaxpr together with the values for its constant variables.
#[derive(Debug)]
pub struct ClosedJaxpr {
    pub jaxpr: Jaxpr,
    pub constants: Box<[DynValue<'static>]>,
}
