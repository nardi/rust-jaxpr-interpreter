//! The control flow primitives `while`, `cond` and `scan`, which evaluate nested Jaxprs.
//!
//! The nested Jaxprs are evaluated with `evaluate_jaxpr`, each with its own environment.

use pyo3::{PyResult, exceptions::PyValueError, prelude::*, types::PyDict};

use crate::dtype::DynValue;
use crate::interpreter::evaluate_jaxpr;
use crate::jaxpr::{AbstractValue, ClosedJaxpr};
use crate::parse::{
    parse_abstract_value, parse_closed_jaxpr, parse_closed_jaxpr_parameter, parse_parameter,
};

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

/// The `scan` primitive, which evaluates a body Jaxpr once for each position along the first axis
/// of its scanned inputs.
///
/// The inputs are the constants, then the initial carry, then the scanned inputs. The body Jaxpr
/// takes the constants, the carry and one slice of each scanned input. It returns the next carry
/// and one slice of each scanned output. The outputs of the primitive are the final carry and the
/// scanned outputs, which contain the slices along a new first axis.
#[derive(Debug)]
pub struct Scan {
    /// The number of positions along the first axis of the scanned inputs.
    pub length: usize,
    /// Whether the positions are visited from the last to the first.
    pub reverse: bool,
    /// The number of inputs that are constants for the body.
    pub constant_count: usize,
    /// The number of inputs that are the initial carry.
    pub carry_count: usize,
    /// The Jaxpr that returns the next carry and the slices of the scanned outputs.
    pub body: ClosedJaxpr,
    /// The shape and dtype of each slice that the body returns for the scanned outputs.
    pub slice_values: Box<[AbstractValue]>,
}

/// Remove the carry values from the body output values and return the values of the slices.
pub(crate) fn split_slice_values(
    output_values: &mut Vec<AbstractValue>,
    carry_count: usize,
) -> PyResult<Box<[AbstractValue]>> {
    if output_values.len() < carry_count {
        return Err(PyValueError::new_err(
            "The body of `scan` has fewer outputs than its carry.",
        ));
    }
    Ok(output_values.split_off(carry_count).into_boxed_slice())
}

impl Scan {
    /// Read the body, the counts and the direction from the parameters.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        let body = parse_closed_jaxpr_parameter(parameters, "jaxpr")?;
        let carry_count: usize = parse_parameter(parameters, "num_carry")?;
        let mut output_values = parameters
            .as_any()
            .get_item("jaxpr")?
            .getattr("out_avals")?
            .try_iter()?
            .map(|value| parse_abstract_value(&value?))
            .collect::<PyResult<Vec<AbstractValue>>>()?;
        let slice_values = split_slice_values(&mut output_values, carry_count)?;
        Ok(Scan {
            length: parse_parameter(parameters, "length")?,
            reverse: parse_parameter(parameters, "reverse")?,
            constant_count: parse_parameter(parameters, "num_consts")?,
            carry_count,
            body,
            slice_values,
        })
    }

    /// Return the number of outputs, which is the size of the body outputs.
    pub fn output_count(&self) -> usize {
        self.body.jaxpr.outputs.len()
    }

    /// Run the body for each position and return the final carry and the scanned outputs.
    pub fn evaluate<'r>(&self, inputs: &[DynValue]) -> PyResult<Vec<DynValue<'r>>> {
        let scanned_start = self.constant_count + self.carry_count;
        if inputs.len() < scanned_start {
            return Err(PyValueError::new_err(
                "The primitive `scan` has fewer inputs than its constants and carry.",
            ));
        }
        let (constants, rest) = inputs.split_at(self.constant_count);
        let (initial_carry, scanned) = rest.split_at(self.carry_count);
        for value in scanned {
            if value.shape().first() != Some(&self.length) {
                return Err(PyValueError::new_err(format!(
                    "A scanned input of `scan` has the shape {:?}, but the length is {}.",
                    value.shape(),
                    self.length
                )));
            }
        }

        let mut carry: Vec<DynValue<'r>> = initial_carry
            .iter()
            .map(|value| value.view().into_owned())
            .collect();
        let mut slices: Vec<Vec<Option<DynValue<'r>>>> = self
            .slice_values
            .iter()
            .map(|_| (0..self.length).map(|_| None).collect())
            .collect();
        for step in 0..self.length {
            let position = if self.reverse {
                self.length - 1 - step
            } else {
                step
            };
            let mut outputs = evaluate_jaxpr(
                &self.body,
                constants
                    .iter()
                    .map(DynValue::view)
                    .chain(carry.iter().map(DynValue::view))
                    .chain(scanned.iter().map(|value| value.index_first_axis(position)))
                    .map(Ok),
            )?;
            let slice_outputs = outputs.split_off(self.carry_count);
            carry = outputs;
            for (positions, slice) in slices.iter_mut().zip(slice_outputs) {
                positions[position] = Some(slice);
            }
        }

        let mut results = carry;
        for (positions, value) in slices.into_iter().zip(&self.slice_values) {
            let ordered: Vec<DynValue> = positions.into_iter().flatten().collect();
            let stacked = DynValue::stack_first_axis(&ordered, value.dtype, &value.shape)?;
            results.push(stacked);
        }
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    //! Tests for the `while`, `cond` and `scan` primitives.

    use super::{Cond, Scan, While, split_slice_values};
    use crate::dtype::DType;
    use crate::dtype::DynValue;
    use crate::dtype::assert_value_eq;
    use crate::jaxpr::ClosedJaxpr;
    use crate::jaxpr::{AbstractValue, Atom, InputVariable, Jaxpr};
    use ndarray::arr0;
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::{PyDictMethods, Python};
    use pyo3::types::PyDict;
    use pyo3::types::PyList;

    /// Create a closed Jaxpr that has no variables, equations or outputs.
    fn empty_closed_jaxpr() -> ClosedJaxpr {
        ClosedJaxpr {
            jaxpr: Jaxpr {
                constant_variables: Box::new([]),
                argument_variables: Box::new([]),
                outputs: Box::new([]),
                equations: Box::new([]),
                variable_count: 0,
            },
            constants: Box::new([]),
        }
    }

    /// Create a closed Jaxpr that takes no arguments and returns the boolean constant `value`.
    fn constant_boolean_jaxpr(value: bool) -> ClosedJaxpr {
        let mut closed_jaxpr = empty_closed_jaxpr();
        closed_jaxpr.jaxpr.outputs =
            Box::new([Atom::Literal(DynValue::Bool(arr0(value).into_dyn().into()))]);
        closed_jaxpr
    }

    /// Create a closed Jaxpr that expects one `float32` argument, so that it fails when called
    /// without arguments.
    fn one_argument_jaxpr() -> ClosedJaxpr {
        let mut closed_jaxpr = empty_closed_jaxpr();
        closed_jaxpr.jaxpr.argument_variables = Box::new([InputVariable {
            index: 0,
            abstract_value: AbstractValue {
                shape: Box::new([]),
                dtype: DType::F32,
            },
        }]);
        closed_jaxpr.jaxpr.variable_count = 1;
        closed_jaxpr
    }

    /// Create a closed Jaxpr that takes one `float32` argument and returns the boolean constant
    /// `value`.
    fn constant_boolean_jaxpr_with_argument(value: bool) -> ClosedJaxpr {
        let mut closed_jaxpr = one_argument_jaxpr();
        closed_jaxpr.jaxpr.outputs = constant_boolean_jaxpr(value).jaxpr.outputs;
        closed_jaxpr
    }

    /// The `while` primitive returns the initial carry when the condition is false at the start.
    #[test]
    fn while_returns_initial_carry_when_condition_is_false() {
        let while_loop = While {
            condition_constant_count: 0,
            condition: constant_boolean_jaxpr_with_argument(false),
            body_constant_count: 0,
            body: empty_closed_jaxpr(),
        };
        let inputs = [DynValue::F32(arr0(1.0).into_dyn().into())];
        let outputs = while_loop.evaluate(&inputs).unwrap();
        assert_value_eq!(outputs[0], F32, arr0(1.0f32).into_dyn());
    }

    /// The `while` primitive raises a `ValueError` for fewer inputs than its constant count.
    #[test]
    fn while_rejects_fewer_inputs_than_constants() {
        Python::initialize();
        Python::attach(|py| {
            let while_loop = While {
                condition_constant_count: 1,
                condition: empty_closed_jaxpr(),
                body_constant_count: 0,
                body: empty_closed_jaxpr(),
            };
            let error = while_loop.evaluate(&[]).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }

    /// The `while` primitive returns the error of the condition Jaxpr when the condition fails.
    #[test]
    fn while_propagates_condition_error() {
        Python::initialize();
        Python::attach(|py| {
            let while_loop = While {
                condition_constant_count: 0,
                condition: one_argument_jaxpr(),
                body_constant_count: 0,
                body: empty_closed_jaxpr(),
            };
            let error = while_loop.evaluate(&[]).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }

    /// The `while` primitive returns the error of the body Jaxpr when the body fails.
    #[test]
    fn while_propagates_body_error() {
        Python::initialize();
        Python::attach(|py| {
            let while_loop = While {
                condition_constant_count: 0,
                condition: constant_boolean_jaxpr(true),
                body_constant_count: 0,
                body: one_argument_jaxpr(),
            };
            let error = while_loop.evaluate(&[]).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }

    /// The `cond` primitive raises a `ValueError` when the `branches` parameter is empty.
    #[test]
    fn cond_parse_rejects_empty_branch_list() {
        Python::initialize();
        Python::attach(|py| {
            let parameters = PyDict::new(py);
            parameters.set_item("branches", PyList::empty(py)).unwrap();
            let error = Cond::parse(&parameters).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }

    /// Create a `Scan` over `length` positions whose body returns its carry and its scanned
    /// input, so that the scanned input is also the scanned output.
    fn passthrough_scan(length: usize, reverse: bool) -> Scan {
        let mut body = empty_closed_jaxpr();
        let argument = |index| InputVariable {
            index,
            abstract_value: AbstractValue {
                shape: Box::new([]),
                dtype: DType::F32,
            },
        };
        body.jaxpr.argument_variables = Box::new([argument(0), argument(1)]);
        body.jaxpr.variable_count = 2;
        body.jaxpr.outputs = Box::new([Atom::Variable(0), Atom::Variable(1)]);
        Scan {
            length,
            reverse,
            constant_count: 0,
            carry_count: 1,
            body,
            slice_values: Box::new([AbstractValue {
                shape: Box::new([]),
                dtype: DType::F32,
            }]),
        }
    }

    /// Create the inputs of `passthrough_scan`, which are a carry and the values 0, 1 and 2.
    fn passthrough_inputs() -> [DynValue<'static>; 2] {
        [
            DynValue::F32(arr0(9.0f32).into_dyn().into()),
            DynValue::F32(ndarray::arr1(&[0.0f32, 1.0, 2.0]).into_dyn().into()),
        ]
    }

    /// The `scan` primitive stacks the slice outputs in the order of the scanned input.
    #[test]
    fn scan_stacks_slices_by_position() {
        for reverse in [false, true] {
            let outputs = passthrough_scan(3, reverse)
                .evaluate(&passthrough_inputs())
                .unwrap();
            assert_value_eq!(outputs[0], F32, arr0(9.0f32).into_dyn());
            assert_value_eq!(
                outputs[1],
                F32,
                ndarray::arr1(&[0.0f32, 1.0, 2.0]).into_dyn()
            );
        }
    }

    /// The `scan` primitive raises a `ValueError` for a scanned input with the wrong length.
    #[test]
    fn scan_rejects_wrong_length() {
        Python::initialize();
        Python::attach(|py| {
            let error = passthrough_scan(4, false)
                .evaluate(&passthrough_inputs())
                .unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }

    /// The `scan` primitive raises a `ValueError` for fewer inputs than its carry.
    #[test]
    fn scan_rejects_fewer_inputs_than_carry() {
        Python::initialize();
        Python::attach(|py| {
            let error = passthrough_scan(3, false).evaluate(&[]).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }

    /// The `scan` primitive returns the error of the body when the body fails.
    #[test]
    fn scan_propagates_body_error() {
        Python::initialize();
        Python::attach(|py| {
            let mut scan = passthrough_scan(3, false);
            scan.body = one_argument_jaxpr();
            let error = scan.evaluate(&passthrough_inputs()).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }

    /// The `scan` primitive returns an empty array for the scanned outputs of a length of zero.
    #[test]
    fn scan_with_length_zero_returns_empty_slices() {
        let inputs = [
            DynValue::F32(arr0(9.0f32).into_dyn().into()),
            DynValue::F32(ndarray::ArrayD::<f32>::zeros(vec![0]).into()),
        ];
        let outputs = passthrough_scan(0, false).evaluate(&inputs).unwrap();
        assert_eq!(outputs[1].shape(), &[0]);
    }

    /// The read of the slice values raises a `ValueError` when the body has fewer outputs than
    /// carries.
    #[test]
    fn split_slice_values_rejects_fewer_outputs_than_carry() {
        Python::initialize();
        Python::attach(|py| {
            let error = split_slice_values(&mut Vec::new(), 1).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }
}
