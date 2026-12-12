//! The interpreter, which evaluates a `ClosedJaxpr` equation by equation.
//!
//! The environment contains one slot for each variable of the Jaxpr. An argument is stored as a
//! view, so the interpreter does not copy the arguments. Each primitive returns owned values,
//! which are moved into their slots.

use pyo3::{
    PyResult,
    exceptions::{PyKeyError, PyTypeError, PyValueError},
};

use crate::dtype::DynValue;
use crate::jaxpr::{Atom, ClosedJaxpr, InputVariable, VariableIndex};

/// The values of the variables in one Jaxpr while it is evaluated.
#[derive(Debug)]
struct Environment<'a> {
    /// The value of each variable, or `None` before the variable is written.
    slots: Vec<Option<DynValue<'a>>>,
}

impl<'a> Environment<'a> {
    /// Create an environment with `variable_count` empty slots.
    fn new(variable_count: usize) -> Self {
        Environment {
            slots: (0..variable_count).map(|_| None).collect(),
        }
    }

    /// Return a view of the value of an atom: the value of a variable, or a literal value.
    fn read<'s>(&'s self, atom: &'s Atom) -> PyResult<DynValue<'s>> {
        match atom {
            Atom::Variable(index) => {
                self.slots[*index]
                    .as_ref()
                    .map(DynValue::view)
                    .ok_or_else(|| {
                        PyKeyError::new_err("The Jaxpr reads a variable before it is written.")
                    })
            }
            Atom::Literal(value) => Ok(value.view()),
        }
    }

    /// Store a value in the slot of a variable.
    fn write(&mut self, index: VariableIndex, value: DynValue<'a>) {
        self.slots[index] = Some(value);
    }

    /// Store values that enter the Jaxpr from outside, and check that each value has the declared
    /// shape and dtype. `description` names the kind of value in the error message.
    fn write_checked(
        &mut self,
        variables: &[InputVariable],
        values: impl Iterator<Item = PyResult<DynValue<'a>>>,
        description: &str,
    ) -> PyResult<()> {
        let mut value_count = 0;
        for value in values {
            let value = value?;
            let Some(variable) = variables.get(value_count) else {
                return Err(PyValueError::new_err(format!(
                    "The Jaxpr expects {} {description} values, but received more.",
                    variables.len()
                )));
            };
            let expected = &variable.abstract_value;
            if value.dtype() != expected.dtype {
                return Err(PyTypeError::new_err(format!(
                    "{description} {value_count} has dtype `{}`, but the Jaxpr expects dtype `{}`.",
                    value.dtype().name(),
                    expected.dtype.name()
                )));
            }
            if value.shape() != &*expected.shape {
                return Err(PyValueError::new_err(format!(
                    "{description} {value_count} has shape {:?}, but the Jaxpr expects shape {:?}.",
                    value.shape(),
                    expected.shape
                )));
            }
            self.write(variable.index, value);
            value_count += 1;
        }
        if value_count != variables.len() {
            return Err(PyValueError::new_err(format!(
                "The Jaxpr expects {} {description} values, but received {value_count}.",
                variables.len()
            )));
        }
        Ok(())
    }

    /// Return owned copies of the output values. A value in a slot is moved out when no later
    /// output reads the same variable, and copied otherwise.
    fn take_outputs<'out>(mut self, outputs: &[Atom]) -> PyResult<Vec<DynValue<'out>>> {
        let mut values = Vec::with_capacity(outputs.len());
        for (position, atom) in outputs.iter().enumerate() {
            let is_same_variable = |later: &Atom| {
                matches!(
                    (atom, later),
                    (Atom::Variable(index), Atom::Variable(later_index)) if index == later_index
                )
            };
            let read_again = outputs[position + 1..].iter().any(is_same_variable);
            let value = match atom {
                Atom::Variable(index) if !read_again => self.slots[*index]
                    .take()
                    .ok_or_else(|| {
                        PyKeyError::new_err("The Jaxpr returns a variable that is never written.")
                    })?
                    .into_owned(),
                _ => self.read(atom)?.into_owned(),
            };
            values.push(value);
        }
        Ok(values)
    }
}

/// Evaluate a `ClosedJaxpr` on the arguments and return the owned output values.
///
/// Each call creates its own environment, so the lifetime `'a` of the arguments is independent of
/// any outer evaluation. The outputs own their data, so their lifetime `'out` is independent of
/// the arguments as well.
pub fn evaluate_jaxpr<'a, 'out>(
    closed_jaxpr: &'a ClosedJaxpr,
    arguments: impl Iterator<Item = PyResult<DynValue<'a>>>,
) -> PyResult<Vec<DynValue<'out>>> {
    let jaxpr = &closed_jaxpr.jaxpr;
    let mut environment = Environment::new(jaxpr.variable_count);
    environment.write_checked(
        &jaxpr.constant_variables,
        closed_jaxpr.constants.iter().map(|value| Ok(value.view())),
        "Constant",
    )?;
    environment.write_checked(&jaxpr.argument_variables, arguments, "Argument")?;

    for equation in jaxpr.equations.iter() {
        let outputs = {
            let inputs = equation
                .inputs
                .iter()
                .map(|atom| environment.read(atom))
                .collect::<PyResult<Vec<_>>>()?;
            equation.primitive.evaluate(&inputs)?
        };
        for (&index, value) in equation.outputs.iter().zip(outputs) {
            environment.write(index, value);
        }
    }

    environment.take_outputs(&jaxpr.outputs)
}
