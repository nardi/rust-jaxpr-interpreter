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
use crate::jaxpr::{Atom, ClosedJaxpr, InputVariable, Jaxpr, VariableIndex};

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

    /// Remove the value in the slot of a variable, so that the memory of the value is released.
    fn release(&mut self, index: VariableIndex) {
        self.slots[index] = None;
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

/// Return, for each variable, the position of the last equation that needs the variable. This is
/// the last equation that reads the variable, or the equation that writes it when no equation
/// reads it. A variable that the Jaxpr returns, and a variable that no equation writes, has no
/// position.
pub(crate) fn find_last_reads(jaxpr: &Jaxpr) -> Vec<Option<usize>> {
    let mut last_reads = vec![None; jaxpr.variable_count];
    for (position, equation) in jaxpr.equations.iter().enumerate() {
        for &index in equation.outputs.iter() {
            last_reads[index] = Some(position);
        }
        for atom in equation.inputs.iter() {
            if let Atom::Variable(index) = atom {
                last_reads[*index] = Some(position);
            }
        }
    }
    for atom in jaxpr.outputs.iter() {
        if let Atom::Variable(index) = atom {
            last_reads[*index] = None;
        }
    }
    last_reads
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

    let last_reads = find_last_reads(jaxpr);
    for (position, equation) in jaxpr.equations.iter().enumerate() {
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
        // Release each value after its last read, and each output that no equation reads. The
        // allocator can then reuse the memory for the outputs of the next equations.
        let read_indices = equation.inputs.iter().filter_map(|atom| match atom {
            Atom::Variable(index) => Some(index),
            Atom::Literal(_) => None,
        });
        for index in read_indices.chain(equation.outputs.iter()) {
            if last_reads[*index] == Some(position) {
                environment.release(*index);
            }
        }
    }

    environment.take_outputs(&jaxpr.outputs)
}

#[cfg(test)]
mod tests {
    //! Tests for the evaluation of a `ClosedJaxpr`.

    use ndarray::{ArrayD, CowArray, IxDyn};
    use pyo3::{PyErr, Python, exceptions::PyKeyError};

    use super::{evaluate_jaxpr, find_last_reads};
    use crate::dtype::DynValue;
    use crate::dtype::{DType, assert_value_eq};
    use crate::jaxpr::{AbstractValue, Equation, Jaxpr};
    use crate::jaxpr::{Atom, ClosedJaxpr, InputVariable, VariableIndex};
    use crate::primitives::{BinaryOperation, Primitive};
    use pyo3::PyResult;
    use pyo3::exceptions::{PyTypeError, PyValueError};

    /// Create an owned `float32` value with the given elements, as a vector.
    fn create_vector<'a>(elements: &[f32]) -> DynValue<'a> {
        let array = ArrayD::from_shape_vec(IxDyn(&[elements.len()]), elements.to_vec()).unwrap();
        DynValue::F32(CowArray::from(array))
    }

    /// Create an input variable for a `float32` vector with `length` elements.
    fn create_input_variable(index: VariableIndex, length: usize) -> InputVariable {
        InputVariable {
            index,
            abstract_value: AbstractValue {
                shape: Box::new([length]),
                dtype: DType::F32,
            },
        }
    }

    /// Create a Jaxpr with the given input variables, equations and outputs.
    fn create_closed_jaxpr(
        constant_variables: Vec<InputVariable>,
        constants: Vec<DynValue<'static>>,
        argument_variables: Vec<InputVariable>,
        equations: Vec<Equation>,
        outputs: Vec<Atom>,
        variable_count: usize,
    ) -> ClosedJaxpr {
        ClosedJaxpr {
            jaxpr: Jaxpr {
                constant_variables: constant_variables.into(),
                argument_variables: argument_variables.into(),
                outputs: outputs.into(),
                equations: equations.into(),
                variable_count,
            },
            constants: constants.into(),
        }
    }

    /// Create a Jaxpr that adds a constant to its argument and returns the sum twice.
    fn create_addition_jaxpr() -> ClosedJaxpr {
        let addition = Equation {
            inputs: Box::new([Atom::Variable(0), Atom::Variable(1)]),
            outputs: Box::new([2]),
            primitive: Primitive::Binary(BinaryOperation::Add),
        };
        create_closed_jaxpr(
            vec![create_input_variable(0, 2)],
            vec![create_vector(&[1.0, 2.0])],
            vec![create_input_variable(1, 2)],
            vec![addition],
            vec![Atom::Variable(2), Atom::Variable(2)],
            3,
        )
    }

    /// `find_last_reads` returns the position of the last equation that needs each variable.
    ///
    /// A returned variable has no position, and an unread output has the position of its equation.
    #[test]
    fn find_last_reads_includes_unread_outputs() {
        let addition = |inputs: [usize; 2], output: usize| Equation {
            inputs: Box::new([Atom::Variable(inputs[0]), Atom::Variable(inputs[1])]),
            outputs: Box::new([output]),
            primitive: Primitive::Binary(BinaryOperation::Add),
        };
        let closed_jaxpr = create_closed_jaxpr(
            vec![],
            vec![],
            vec![create_input_variable(0, 2), create_input_variable(1, 2)],
            vec![
                addition([0, 1], 2),
                addition([2, 2], 3),
                addition([2, 3], 4),
            ],
            vec![Atom::Variable(4)],
            5,
        );
        let last_reads = find_last_reads(&closed_jaxpr.jaxpr);
        assert_eq!(last_reads, vec![Some(0), Some(0), Some(2), Some(2), None]);
        let unread = create_closed_jaxpr(
            vec![],
            vec![],
            vec![create_input_variable(0, 2)],
            vec![addition([0, 0], 1), addition([0, 1], 2)],
            vec![Atom::Variable(2)],
            3,
        );
        assert_eq!(find_last_reads(&unread.jaxpr), vec![Some(1), Some(1), None]);
        let dead = create_closed_jaxpr(
            vec![],
            vec![],
            vec![create_input_variable(0, 2)],
            vec![addition([0, 0], 1)],
            vec![Atom::Variable(0)],
            2,
        );
        assert_eq!(find_last_reads(&dead.jaxpr), vec![None, Some(0)]);
    }

    /// Evaluate `closed_jaxpr` on `arguments`.
    fn evaluate<'a>(
        closed_jaxpr: &'a ClosedJaxpr,
        arguments: Vec<DynValue<'a>>,
    ) -> PyResult<Vec<DynValue<'static>>> {
        evaluate_jaxpr(closed_jaxpr, arguments.into_iter().map(Ok))
    }

    /// Return `true` if `error` is an instance of the Python exception type `T`.
    fn is_error_type<T: pyo3::PyTypeInfo>(error: &PyErr) -> bool {
        Python::initialize();
        Python::attach(|py| error.is_instance_of::<T>(py))
    }

    /// An output that is returned twice is copied for the first position and moved for the last.
    #[test]
    fn evaluate_jaxpr_returns_repeated_output() {
        let outputs = evaluate(&create_addition_jaxpr(), vec![create_vector(&[3.0, 4.0])]).unwrap();
        let expected_output = ndarray::array![4.0f32, 6.0].into_dyn();
        assert_eq!(outputs.len(), 2);
        for output in outputs {
            assert_value_eq!(output, F32, expected_output);
        }
    }

    /// A literal output is copied from the Jaxpr.
    #[test]
    fn evaluate_jaxpr_returns_literal_output() {
        let closed_jaxpr = create_closed_jaxpr(
            vec![],
            vec![],
            vec![],
            vec![],
            vec![Atom::Literal(create_vector(&[5.0]))],
            0,
        );
        let outputs = evaluate(&closed_jaxpr, vec![]).unwrap();
        assert_eq!(outputs[0].shape(), &[1]);
    }

    /// An argument with a different dtype or shape than its input variable is rejected.
    #[test]
    fn evaluate_jaxpr_rejects_wrong_argument() {
        let closed_jaxpr = create_addition_jaxpr();
        let integer_argument = DynValue::I32(CowArray::from(ArrayD::zeros(IxDyn(&[2]))));
        let error = evaluate(&closed_jaxpr, vec![integer_argument]).unwrap_err();
        assert!(is_error_type::<PyTypeError>(&error));
        let error = evaluate(&closed_jaxpr, vec![create_vector(&[1.0])]).unwrap_err();
        assert!(is_error_type::<PyValueError>(&error));
    }

    /// Too many or too few arguments are rejected.
    #[test]
    fn evaluate_jaxpr_rejects_wrong_argument_count() {
        let closed_jaxpr = create_addition_jaxpr();
        let error = evaluate(&closed_jaxpr, vec![]).unwrap_err();
        assert!(is_error_type::<PyValueError>(&error));
        let arguments = vec![create_vector(&[1.0, 2.0]), create_vector(&[1.0, 2.0])];
        let error = evaluate(&closed_jaxpr, arguments).unwrap_err();
        assert!(is_error_type::<PyValueError>(&error));
    }

    /// A constant that does not match its input variable is rejected.
    #[test]
    fn evaluate_jaxpr_rejects_wrong_constant() {
        let closed_jaxpr = create_closed_jaxpr(
            vec![create_input_variable(0, 2)],
            vec![create_vector(&[1.0])],
            vec![],
            vec![],
            vec![],
            1,
        );
        let error = evaluate(&closed_jaxpr, vec![]).unwrap_err();
        assert!(is_error_type::<PyValueError>(&error));
    }

    /// A variable that is read or returned before it is written raises a `KeyError`.
    #[test]
    fn evaluate_jaxpr_rejects_unwritten_variable() {
        let addition = Equation {
            inputs: Box::new([Atom::Variable(0)]),
            outputs: Box::new([1]),
            primitive: Primitive::Binary(BinaryOperation::Add),
        };
        let reading_jaxpr = create_closed_jaxpr(vec![], vec![], vec![], vec![addition], vec![], 2);
        let error = evaluate(&reading_jaxpr, vec![]).unwrap_err();
        assert!(is_error_type::<PyKeyError>(&error));
        let returning_jaxpr =
            create_closed_jaxpr(vec![], vec![], vec![], vec![], vec![Atom::Variable(0)], 1);
        let error = evaluate(&returning_jaxpr, vec![]).unwrap_err();
        assert!(is_error_type::<PyKeyError>(&error));
    }
}
