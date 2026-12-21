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
    /// For each variable, the position of the last equation that needs the variable. This is the
    /// last equation that reads the variable, or the equation that writes it when no equation
    /// reads it. A variable that the Jaxpr returns, and a variable that no equation writes, has
    /// no position. `Jaxpr::new` computes the positions, so a change to `equations` or `outputs`
    /// after the creation makes them wrong.
    pub last_reads: Box<[Option<usize>]>,
}

impl Jaxpr {
    /// Create a Jaxpr and compute the last read of each variable.
    pub fn new(
        constant_variables: Box<[InputVariable]>,
        argument_variables: Box<[InputVariable]>,
        outputs: Box<[Atom]>,
        equations: Box<[Equation]>,
        variable_count: usize,
    ) -> Jaxpr {
        let mut last_reads = vec![None; variable_count];
        for (position, equation) in equations.iter().enumerate() {
            for &index in equation.outputs.iter() {
                last_reads[index] = Some(position);
            }
            for atom in equation.inputs.iter() {
                if let Atom::Variable(index) = atom {
                    last_reads[*index] = Some(position);
                }
            }
        }
        for atom in outputs.iter() {
            if let Atom::Variable(index) = atom {
                last_reads[*index] = None;
            }
        }
        Jaxpr {
            constant_variables,
            argument_variables,
            outputs,
            equations,
            variable_count,
            last_reads: last_reads.into(),
        }
    }
}

/// A Jaxpr together with the values for its constant variables.
#[derive(Debug)]
pub struct ClosedJaxpr {
    pub jaxpr: Jaxpr,
    pub constants: Box<[DynValue<'static>]>,
}

#[cfg(test)]
mod tests {
    //! Tests for the data model of a Jaxpr. The types only contain data, so the tests check how
    //! they combine.

    use ndarray::{ArrayD, CowArray, IxDyn};

    use super::{AbstractValue, Atom, ClosedJaxpr, Equation, InputVariable, Jaxpr, VariableIndex};
    use crate::dtype::DType;
    use crate::dtype::DynValue;
    use crate::primitives::Primitive;

    /// Create an input variable with the given slot and a scalar `float32` declaration.
    fn create_input_variable(index: VariableIndex) -> InputVariable {
        InputVariable {
            index,
            abstract_value: AbstractValue {
                shape: Box::new([]),
                dtype: DType::F32,
            },
        }
    }

    /// An abstract value is equal to another one with the same shape and dtype.
    #[test]
    fn abstract_values_compare_by_shape_and_dtype() {
        let first = AbstractValue {
            shape: Box::new([2, 3]),
            dtype: DType::F32,
        };
        let same = AbstractValue {
            shape: Box::new([2, 3]),
            dtype: DType::F32,
        };
        let other_shape = AbstractValue {
            shape: Box::new([3, 2]),
            dtype: DType::F32,
        };
        assert_eq!(first, same);
        assert_ne!(first, other_shape);
    }

    /// An equation can contain a variable and a literal as inputs.
    #[test]
    fn equation_contains_variable_and_literal_inputs() {
        let literal = DynValue::F32(CowArray::from(ArrayD::zeros(IxDyn(&[]))));
        let primitive = crate::primitives::BinaryOperation::parse("add")
            .map(Primitive::Binary)
            .unwrap();
        let equation = Equation {
            inputs: Box::new([Atom::Variable(0), Atom::Literal(literal)]),
            outputs: Box::new([1]),
            primitive,
        };
        assert!(matches!(equation.inputs[0], Atom::Variable(0)));
        assert!(matches!(equation.inputs[1], Atom::Literal(_)));
        assert_eq!(equation.outputs.as_ref(), &[1]);
    }

    /// A closed Jaxpr contains one constant value for each constant variable.
    #[test]
    fn closed_jaxpr_contains_constants_and_equations() {
        let constant = DynValue::F32(CowArray::from(ArrayD::zeros(IxDyn(&[]))));
        let jaxpr = Jaxpr::new(
            Box::new([create_input_variable(0)]),
            Box::new([create_input_variable(1)]),
            Box::new([Atom::Variable(1)]),
            Box::new([]),
            2,
        );
        let closed_jaxpr = ClosedJaxpr {
            jaxpr,
            constants: Box::new([constant]),
        };
        assert_eq!(closed_jaxpr.constants.len(), 1);
        assert_eq!(
            closed_jaxpr.jaxpr.constant_variables.len(),
            closed_jaxpr.constants.len()
        );
        assert_eq!(closed_jaxpr.jaxpr.variable_count, 2);
    }
}
